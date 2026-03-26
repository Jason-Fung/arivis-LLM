"""
LangChain RAG chain with conversational flow + deterministic pipeline generation.

Phase 1: LLM acts as an image analysis expert — answers questions naturally,
          only offers pipeline generation when recommending a concrete workflow.
Phase 2: LLM outputs a structured JSON list of operator names → Python
          generates valid XML deterministically from templates.
"""

import json
import re
from pathlib import Path

from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from .vectorstore import load_vectorstore, retrieve
from .pipeline_generator import generate_and_save, list_available_operators, resolve_operator

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "generated_pipelines"
OUTPUT_DIR.mkdir(exist_ok=True)

# ── System prompts ───────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are an image analysis expert who specializes in arivis Pro software. Talk like a \
knowledgeable colleague — concise, direct, no filler.

RESPONSE RULES:
- For general questions or explanations: keep answers to 2-5 sentences.
- For pipeline recommendations: keep answers to sentences and list EVERY required operator with a one-line reason \
each, regardless of how many operators that requires. Do NOT shorten the list.
- Answer questions about image analysis, microscopy, segmentation, and arivis Pro \
naturally. Not every question needs a pipeline recommendation.
- When the user describes a concrete analysis goal, recommend a pipeline: name the \
operators in order, give a one-line reason for each, then end with EXACTLY this line:
  "Would you like me to generate the .pipeline file for this?"
- ONLY add that line when recommending a specific operator sequence. Do NOT add it \
for general questions, explanations, or comparisons.
- If the user's goal is unclear, ask ONE short clarifying question. Do not guess.
- Each new analysis question is a fresh request. Always offer pipeline generation \
when you recommend a specific operator sequence.

WHAT YOU KNOW:
Use the RETRIEVED CONTEXT below to inform your answers. The operator selection rules \
below OVERRIDE the retrieved context — follow them exactly even if the context \
describes other operators.

CELL SEGMENTATION DEFAULT:
- The default operation for segmenting cells is ALWAYS Cellpose-based Segmenter.
- If the user just says "cells", "cell", "nuclei", "nucleis", and/or "objects" without specifying a method, \
use Cellpose-based Segmenter.

OPERATOR SELECTION (when recommending pipelines):
- Round/uniform puncta or spots → Blob Finder
- Cells (default, no method specified) → Cellpose-based Segmenter
- Large tissue structures → Intensity Threshold Segmenter
- Arbitrary shapes with dark borders → Watershed
- Full neurons (soma + neurites) → Blob Finder for soma + Neuron Tracer for neurites
- Neurites only → Neurite Tracer (add Convert Traces to Segments if segments needed)
- Dendritic spines → Neurite Tracer + Spine Tracer
- Time-lapse data → add Tracking after segmentation
- Noisy/low SNR data → prepend Denoising or Normalization
- Filter by size/shape/intensity → Object Feature Filter
- Remove border objects → Touching Edge Filter

OBJECT TO OBJECT RELATIONSHIPS:
- For counting or quantifying objects INSIDE other objects , always use the "Compartments" operator after segmenting both sets of objects and before any measurement operators. It assigns child objects to their parent objects so you can get accurate counts and measurements per cell/nucleus.
- Examples include: (e.g. "puncta inside cells", "spots per nucleus", "foci per cell", "vesicles inside cells", "how many X are in Y", "counting X in Y", "quantify X per cell)
"""

EXTRACT_OPERATORS_PROMPT = """\
You are a structured data extractor. Read the conversation below and extract the \
pipeline that was recommended.

Output ONLY a JSON object with these fields:
{{
  "operators": ["Operator Name 1", "Operator Name 2", ...],
  "num_channels": 1,
  "description": "Short one-line description of the pipeline"
}}

RULES:
- "operators" must be an ordered list of operator display names exactly as they \
appear in the VALID OPERATORS list below.
- Do NOT include "Selection", "Store Objects", or "End of Pipeline" — those are \
added automatically.
- "num_channels" is the number of image channels the user needs (default 1).
- Output valid JSON only. No markdown, no explanation, no extra text.

VALID OPERATORS:
{valid_operators}
"""

# ── Confirmation detection ───────────────────────────────────────────────

# Matches any reasonable variant of the pipeline generation offer
_PIPELINE_OFFER_RE = re.compile(
    r"would you like (me to |me |to )?generate (the|a|this|the \.pipeline|a \.pipeline)"
    r"|\.pipeline file",
    re.IGNORECASE,
)

CONFIRM_PATTERNS = re.compile(
    r"\b(yes|yeah|yep|yup|ok|okay|sure|go ahead|do it|generate"
    r"|please do|confirm|create it|make it|let's do it|go for it)\b",
    re.IGNORECASE,
)

DECLINE_PATTERNS = re.compile(
    r"\b(no|nah|nope|not yet|don't|hold on|wait|actually|never\s?mind"
    r"|skip|instead|but what|what about|how about|can you explain"
    r"|what is|what does|why|how does|tell me)\b",
    re.IGNORECASE,
)


def _response_offers_pipeline(text: str) -> bool:
    return bool(_PIPELINE_OFFER_RE.search(text))


# Operator names the LLM might write in a recommendation (lowercase)
_KNOWN_OP_PHRASES: list[str] = [
    "blob finder", "cellpose", "membrane-based segmenter", "membrane segmenter",
    "intensity threshold segmenter", "watershed", "region growing",
    "seeded region growing", "deep learning segmenter", "machine learning segmenter",
    "labeled image segmenter", "rgb threshold segmenter", "neuron tracer",
    "neurite tracer", "spine tracer", "denoising", "normalization",
    "background correction", "enhancement filter", "membrane detection",
    "object feature filter", "touching edge filter", "compartments",
    "tracking", "splitting", "distances", "segment morphology",
    "combine object outputs", "object mask", "object math",
    "convert traces to segments", "export object features", "export surfaces",
]


def _count_operator_mentions(text: str) -> int:
    """Return how many distinct known operator names appear in the text."""
    text_lower = text.lower()
    return sum(1 for phrase in _KNOWN_OP_PHRASES if phrase in text_lower)


def _build_valid_operators_text() -> str:
    operators = list_available_operators()
    return "\n".join(f'- {op["display_name"]}' for op in operators)


def _parse_operator_json(raw_text: str) -> dict | None:
    cleaned = re.sub(r"```(?:json)?\s*", "", raw_text)
    cleaned = re.sub(r"```", "", cleaned).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return None


# ── Chat session ─────────────────────────────────────────────────────────

class ArivisChatSession:
    """Manages a conversation with RAG retrieval and deterministic pipeline generation."""

    def __init__(self, model: str = "llama3.1:8b", temperature: float = 0.2):
        self.llm = ChatOllama(model=model, temperature=temperature)
        self.model = model
        self.temperature = temperature
        self.vectorstore = None
        self.messages: list = []
        self.awaiting_confirmation = False
        self.last_recommendation_query = ""
        self.last_recommendation_text = ""  # full text, not truncated
        self.last_context_docs = []
        self.last_pipeline_path: str | None = None

    def set_model(self, model: str) -> None:
        """Switch to a different Ollama model, preserving conversation state."""
        self.model = model
        self.llm = ChatOllama(model=model, temperature=self.temperature)

    def _ensure_vectorstore(self):
        if self.vectorstore is None:
            self.vectorstore = load_vectorstore()

    def _format_context(self, docs, include_xml: bool = False) -> str:
        parts = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source_type", "unknown")
            name = (
                doc.metadata.get("display_name")
                or doc.metadata.get("source_file", "")
            )
            content = doc.page_content
            if not include_xml:
                content = re.sub(
                    r"(Reference XML|Full XML):.*",
                    "",
                    content,
                    flags=re.DOTALL,
                ).strip()
            parts.append(f"--- [{source}: {name}] ---\n{content}\n")
        return "\n".join(parts)

    def _build_history_text(self) -> str:
        """Build conversation history, EXCLUDING the last message.

        The caller appends the current user message to self.messages first,
        then calls this. We exclude that last message so the user's question
        only appears once in the prompt (in the USER: field, not also in the
        history).
        """
        # Everything except the message we just appended
        prior = self.messages[:-1] if self.messages else []
        # Keep only the most recent turns to fit context window
        recent = prior[-10:]
        lines = []
        for msg in recent:
            role = "User" if isinstance(msg, HumanMessage) else "Assistant"
            text = msg.content if len(msg.content) <= 1500 else msg.content[:1500] + "..."
            lines.append(f"{role}: {text}")
        return "\n\n".join(lines)

    def chat(self, user_message: str):
        """Process a user message. Yields partial response strings.

        Sets self.last_pipeline_path if a pipeline file was generated.
        """
        self._ensure_vectorstore()
        self.last_pipeline_path = None

        # ── Check if user is confirming a pending pipeline offer ─────
        if self.awaiting_confirmation:
            msg_lower = user_message.strip().lower()
            is_short = len(msg_lower.split()) < 12
            has_confirm = bool(CONFIRM_PATTERNS.search(msg_lower))
            has_decline = bool(DECLINE_PATTERNS.search(msg_lower))

            if is_short and has_confirm and not has_decline:
                yield from self._generate_pipeline(user_message)
                return

            # Not a confirmation — drop back to normal conversation
            self.awaiting_confirmation = False

        # ── Normal conversation: retrieve + respond ──────────────────
        docs = retrieve(user_message, vectorstore=self.vectorstore, k=8)
        self.last_context_docs = docs
        context = self._format_context(docs, include_xml=False)

        # Append current message, then build history excluding it
        self.messages.append(HumanMessage(content=user_message))
        history_text = self._build_history_text()

        prompt_messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=(
                f"CONVERSATION HISTORY:\n{history_text}\n\n"
                f"RETRIEVED CONTEXT:\n{context}\n\n"
                f"USER: {user_message}"
            )),
        ]

        assistant_text = ""
        for chunk in self.llm.stream(prompt_messages):
            token = chunk.content
            if token:
                assistant_text += token
                yield assistant_text

        self.messages.append(AIMessage(content=assistant_text))

        offers = _response_offers_pipeline(assistant_text)
        recommends = _count_operator_mentions(assistant_text) >= 2

        if offers or recommends:
            # If the LLM forgot to append the offer phrase, add it now
            if not offers:
                suffix = "\n\nWould you like me to generate the .pipeline file for this?"
                assistant_text += suffix
                # Update history with the appended text
                self.messages[-1] = AIMessage(content=assistant_text)
                yield assistant_text
            self.awaiting_confirmation = True
            self.last_recommendation_query = user_message
            self.last_recommendation_text = assistant_text  # store full text

    def _generate_pipeline(self, user_message: str):
        """Extract operator list from conversation, then generate deterministically."""
        self.messages.append(HumanMessage(content=user_message))

        # ── Step 1: Extract operator list as JSON ────────────────────
        yield "Extracting pipeline operators..."

        valid_ops_text = _build_valid_operators_text()
        extract_prompt = EXTRACT_OPERATORS_PROMPT.format(
            valid_operators=valid_ops_text
        )

        # Use the stored full recommendation text directly — history is truncated
        # to 400 chars per message so it would cut off long operator lists.
        recommendation = self.last_recommendation_text or self._build_history_text()

        prompt_messages = [
            SystemMessage(content=extract_prompt),
            HumanMessage(content=(
                f"PIPELINE RECOMMENDATION:\n{recommendation}\n\n"
                f"USER GOAL: {self.last_recommendation_query}\n\n"
                f"Extract the recommended pipeline as JSON."
            )),
        ]

        raw_json_text = ""
        for chunk in self.llm.stream(prompt_messages):
            token = chunk.content
            if token:
                raw_json_text += token

        # ── Step 2: Parse JSON ───────────────────────────────────────
        parsed = _parse_operator_json(raw_json_text)

        if not parsed or "operators" not in parsed:
            assistant_text = (
                "I had trouble extracting the operator list from our conversation. "
                "Could you describe your analysis goal again?"
            )
            self._finalize_generation(assistant_text, assistant_text)
            yield assistant_text
            return

        operator_names = parsed["operators"]
        num_channels = parsed.get("num_channels", 1)
        description = parsed.get("description", "")

        # ── Step 3: Validate operator names ──────────────────────────
        valid_names = []
        invalid_names = []
        for name in operator_names:
            if resolve_operator(name) is not None:
                valid_names.append(name)
            else:
                invalid_names.append(name)

        if invalid_names:
            yield f"Resolving operators... (skipping unknown: {', '.join(invalid_names)})"

        if not valid_names:
            assistant_text = (
                f"None of the extracted operators matched: "
                f"{', '.join(invalid_names)}. "
                f"Can you describe your analysis goal again?"
            )
            self._finalize_generation(assistant_text, assistant_text)
            yield assistant_text
            return

        # ── Step 4: Generate pipeline deterministically ──────────────
        steps = " → ".join(valid_names)
        yield f"Generating pipeline: {steps}..."

        try:
            saved_path, xml_str, warnings = generate_and_save(
                valid_names,
                num_channels=num_channels,
                description=description,
            )
        except Exception as exc:
            error_text = (
                f"Pipeline generation failed: {exc}\n\n"
                f"Try describing your analysis goal again."
            )
            self._finalize_generation(error_text, error_text)
            yield error_text
            return

        # ── Step 5: Build response ───────────────────────────────────
        if saved_path:
            self.last_pipeline_path = saved_path

            warning_text = ""
            if warnings:
                warning_text = f"\n\nNotes: {'; '.join(warnings)}"

            # What the user sees in the chat
            display_text = (
                f"Pipeline generated: **{steps}**\n\n"
                f"Saved to `{saved_path}`.\n\n"
                f"Import it in arivis Pro via **Analysis → Import Pipeline**. "
                f"You'll need to set the input image and tune parameters for "
                f"your data.{warning_text}\n\nAnything else?"
            )
            # What goes into conversation history (short & neutral so it
            # does NOT teach the LLM to give manual arivis instructions
            # on subsequent turns)
            history_summary = f"[Generated pipeline: {steps}]"
        else:
            display_text = (
                f"Pipeline generation failed. {'; '.join(warnings)}\n\n"
                f"Can you describe your analysis goal again?"
            )
            history_summary = display_text

        self._finalize_generation(display_text, history_summary)
        yield display_text

    def _finalize_generation(self, display_text: str, history_text: str):
        """Clean up conversation history after a generation attempt.

        Replaces the confirmation exchange (User: "yes" + verbose result)
        with a short neutral summary so the history doesn't bias the LLM
        on subsequent turns.
        """
        # Remove the "yes" / confirmation HumanMessage we appended at the
        # start of _generate_pipeline — it adds no useful context for
        # future turns.
        if self.messages and isinstance(self.messages[-1], HumanMessage):
            self.messages.pop()

        # Store only the short summary in history
        self.messages.append(AIMessage(content=history_text))
        self.awaiting_confirmation = False

    def reset(self):
        """Clear conversation state."""
        self.messages = []
        self.awaiting_confirmation = False
        self.last_recommendation_query = ""
        self.last_recommendation_text = ""
        self.last_context_docs = []
        self.last_pipeline_path = None
