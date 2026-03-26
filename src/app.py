"""
Gradio UI for the Arivis RAG Pipeline Assistant.
"""

import sys
from pathlib import Path

import gradio as gr
import requests

# Ensure src package is importable when running as `python src/app.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingest import build_documents
from src.vectorstore import build_vectorstore, load_vectorstore, delete_vectorstore, CHROMA_DIR
from src.rag_chain import ArivisChatSession

# ── Global state ─────────────────────────────────────────────────────────
session = ArivisChatSession()


def get_ollama_models() -> list[str]:
    """Fetch the list of locally available Ollama models."""
    try:
        resp = requests.get("http://localhost:11434/api/tags", timeout=5)
        resp.raise_for_status()
        models = [m["name"] for m in resp.json().get("models", [])]
        return sorted(models) if models else ["llama3.1:8b"]
    except Exception:
        return ["llama3.1:8b"]


def index_status() -> str:
    """Check whether the ChromaDB index exists."""
    if CHROMA_DIR.exists():
        try:
            vs = load_vectorstore()
            count = vs._collection.count()
            return f"Index loaded — {count} documents"
        except Exception:
            return "Index directory exists but may be corrupted"
    return "No index found — click **Build Index** to create one"


def build_index(progress=gr.Progress()):
    """Run the full ingestion + embedding pipeline."""
    try:
        progress(0, desc="Closing existing index...")
        # Release any open ChromaDB client before deleting files
        session.vectorstore = None

        progress(0.05, desc="Deleting old index...")
        delete_vectorstore()

        progress(0.1, desc="Parsing operator XMLs and descriptions...")
        docs = build_documents()

        progress(0.5, desc=f"Embedding {len(docs)} documents (this may take a few minutes)...")
        vs = build_vectorstore(docs)

        # Reload into session
        session.vectorstore = vs
        count = vs._collection.count()
        return f"Index built successfully — {count} documents indexed"
    except Exception as e:
        return f"Build failed: {e}"


def chat_fn(user_message: str, history: list[dict]):
    """Streaming chat callback for Gradio Chatbot."""
    if not user_message.strip():
        yield history, "", gr.update(visible=False, value=None)
        return

    # Append user message
    history = history + [{"role": "user", "content": user_message}]
    # Add empty assistant message that we'll fill incrementally
    history = history + [{"role": "assistant", "content": ""}]

    try:
        for partial_text in session.chat(user_message):
            history[-1]["content"] = partial_text
            yield history, "", gr.update(visible=False, value=None)
    except FileNotFoundError:
        history[-1]["content"] = (
            "The vector index has not been built yet. "
            "Please click the **Build Index** button first."
        )
        yield history, "", gr.update(visible=False, value=None)
        return
    except Exception as e:
        history[-1]["content"] = (
            f"Error: {e}\n\nMake sure Ollama is running with the llama3.1:8b model."
        )
        yield history, "", gr.update(visible=False, value=None)
        return

    # Final yield with download file if a pipeline was generated
    if session.last_pipeline_path:
        yield history, "", gr.update(visible=True, value=session.last_pipeline_path)
    else:
        yield history, "", gr.update(visible=False, value=None)


def reset_chat():
    """Clear the conversation."""
    session.reset()
    return [], "", gr.update(visible=False, value=None)


def set_model(model_name: str) -> str:
    """Switch the active Ollama model."""
    if model_name:
        session.set_model(model_name)
        return f"Model set to {model_name}"
    return "No model selected"


# ── Gradio UI ────────────────────────────────────────────────────────────

with gr.Blocks(
    title="Arivis Pipeline Assistant",
    theme=gr.themes.Soft(),
) as app:
    gr.Markdown(
        "# Arivis Pipeline Assistant\n"
        "Describe your image analysis goal and I'll recommend an arivis Pro pipeline.\n"
        "Once you approve, I'll generate a `.pipeline` XML file you can import directly."
    )

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Settings")
            index_label = gr.Textbox(
                label="Index Status",
                value=index_status,
                interactive=False,
            )
            build_btn = gr.Button("Build Index", variant="secondary")
            build_btn.click(
                fn=build_index,
                inputs=[],
                outputs=[index_label],
            )

            gr.Markdown("---")
            model_dropdown = gr.Dropdown(
                label="Ollama Model",
                choices=get_ollama_models(),
                value=session.model,
                interactive=True,
            )
            model_status = gr.Textbox(
                label="",
                value="",
                interactive=False,
                show_label=False,
                visible=False,
            )
            model_dropdown.change(
                fn=set_model,
                inputs=[model_dropdown],
                outputs=[model_status],
            )

            gr.Markdown("---")
            clear_btn = gr.Button("New Conversation", variant="secondary")

            gr.Markdown("---")
            download_file = gr.File(
                label="Download Pipeline",
                visible=False,
                interactive=False,
            )

        with gr.Column(scale=3):
            chatbot = gr.Chatbot(
                label="Chat",
                height=520,
                type="messages",
                show_copy_button=True,
            )
            with gr.Row():
                msg_box = gr.Textbox(
                    placeholder="Describe your analysis goal, e.g. 'I want to segment cells and count puncta inside each cell'",
                    label="Your message",
                    scale=5,
                    lines=2,
                )
                send_btn = gr.Button("Send", variant="primary", scale=1)

    # Wire events
    send_btn.click(
        fn=chat_fn,
        inputs=[msg_box, chatbot],
        outputs=[chatbot, msg_box, download_file],
    )
    msg_box.submit(
        fn=chat_fn,
        inputs=[msg_box, chatbot],
        outputs=[chatbot, msg_box, download_file],
    )
    clear_btn.click(
        fn=reset_chat,
        inputs=[],
        outputs=[chatbot, msg_box, download_file],
    )


if __name__ == "__main__":
    app.launch(server_name="127.0.0.1", server_port=7860)
