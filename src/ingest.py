"""
Ingest arivis dataset (operator XMLs, example pipelines, PDF manual)
into LangChain Document objects ready for embedding.
"""

import json
import re
from pathlib import Path
from xml.etree import ElementTree as ET

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── paths ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
OPERATORS_DIR = ROOT / "dataset" / "individual-operators"
PIPELINES_DIR = ROOT / "dataset" / "pipelines"
PDF_PATH = ROOT / "dataset" / "pdfs" / "arivisPro Help.pdf"
DESC_JSON = OPERATORS_DIR / "arivisPro_Analysis_Desc.json"

# Utility operation type-ids that appear in every pipeline
UTILITY_OPS = {
    "arivis.analysis.selection",
    "arivis.analysis.voxelresult",
    "arivis.analysis.store.StoreObjects",
    "arivis.analysis.store.StoreAnnotation",
    "arivis.analysis.endOfPipeline",
}

# ── Use-case phrases for embedding enrichment ────────────────────────────
# Maps operator type-ids to natural-language phrases that users would
# actually type. These get appended to the document content so semantic
# search can match everyday language to the correct operator.
USE_CASE_PHRASES: dict[str, list[str]] = {
    "arivis.analysis.volume.Compartmentalization": [
        "put objects inside other objects",
        "count puncta inside cells",
        "count spots inside nuclei",
        "classify objects as inside or outside",
        "which puncta are inside which cells",
        "subcellular localization",
        "objects within objects",
        "parent child object relationship",
        "assign spots to cells",
        "how many puncta per cell",
        "colocalization of objects",
        "count foci per cell",
        "count vesicles inside cells",
        "how many spots are in each cell",
        "count organelles per cell",
        "puncta inside nucleus",
        "spots per nucleus",
        "foci per nucleus",
        "dots inside cells",
        "dots inside nuclei",
        "objects inside cells",
        "measure colocalization",
        "which cell does each spot belong to",
        "assign puncta to parent cells",
        "nest objects inside parent objects",
        "count per parent",
        "quantify subcellular objects",
        "puncta analysis inside cells",
        "count objects per region",
        "how many inside",
    ],
    "arivis.analysis.segmentation.BlobFinder": [
        "detect round objects",
        "find spots",
        "detect puncta",
        "detect nuclei",
        "find particles",
        "detect cells that are round",
        "find bright dots",
        "detect fluorescent spots",
    ],
    "arivis.analysis.segmentation.CellposeSegmentationOperation": [
        "segment cells with AI",
        "detect cells with deep learning",
        "segment irregular cells",
        "detect touching cells",
        "AI cell segmentation",
        "automatic cell detection",
        "segment cells that are not round",
    ],
    "arivis.analysis.tracking.Tracking": [
        "track cells over time",
        "follow objects across frames",
        "link objects between time points",
        "time-lapse tracking",
        "track particles over time",
        "motion tracking",
        "track movement",
    ],
    "arivis.analysis.volume.FeatureFilter": [
        "filter objects by size",
        "remove small objects",
        "remove large objects",
        "filter by volume",
        "filter by intensity",
        "filter by area",
        "keep only objects that meet criteria",
        "remove unwanted detections",
        "filter by shape",
    ],
    "arivis.analysis.volume.TouchingEdgeFilter": [
        "remove objects touching the edge",
        "remove border objects",
        "exclude objects at image boundary",
        "filter out edge objects",
        "remove incomplete objects at border",
    ],
    "arivis.analysis.voxel.Denoising": [
        "reduce noise",
        "smooth noisy image",
        "denoise image",
        "clean up noisy data",
        "Gaussian smoothing",
        "image is too noisy",
        "improve signal to noise",
    ],
    "arivis.analysis.voxel.Normalization": [
        "normalize intensity",
        "correct uneven brightness",
        "normalize across time points",
        "intensity normalization",
        "correct photobleaching",
        "even out intensity",
    ],
    "arivis.analysis.voxel.BackgroundCorrection": [
        "subtract background",
        "remove background",
        "correct uneven illumination",
        "background subtraction",
        "fix uneven lighting",
        "rolling ball background",
    ],
    "arivis.analysis.segmentation.IntensityThreshold": [
        "threshold segmentation",
        "segment by intensity",
        "Otsu thresholding",
        "manual threshold",
        "detect bright regions",
        "detect large structures",
        "segment tissue regions",
    ],
    "arivis.analysis.segmentation.SimpleWatershed": [
        "watershed segmentation",
        "split touching objects",
        "separate merged objects",
        "detect objects with dark borders",
        "segment objects separated by dark gaps",
    ],
    "arivis.analysis.segmentation.MembraneWatershed": [
        "segment cells by membrane",
        "membrane-based segmentation",
        "detect cells from membrane staining",
        "watershed on membrane channel",
        "cell boundary segmentation",
    ],
    "arivis.analysis.voxel.MembraneDetection": [
        "enhance membrane signal",
        "detect membranes",
        "improve membrane visibility",
        "membrane enhancement",
        "enhance cell boundaries",
    ],
    "arivis.analysis.segmentation.NeuronTracer": [
        "trace neurites",
        "trace dendrites",
        "trace axons",
        "detect neuronal processes",
        "neurite tracing",
        "trace thin structures",
    ],
    "arivis.analysis.volume.NeuronTracerFromCellBody": [
        "trace neurons from cell body",
        "trace neurites from soma",
        "full neuron reconstruction",
        "trace dendrites from cell body",
    ],
    "arivis.analysis.volume.SpineTracer": [
        "detect dendritic spines",
        "trace spines",
        "spine detection",
        "find spines on dendrites",
    ],
    "arivis.analysis.volume.Distances": [
        "measure distance between objects",
        "distance measurement",
        "how far apart are objects",
        "nearest neighbor distance",
        "closest object distance",
    ],
    "arivis.analysis.volume.ObjectSplit": [
        "split merged objects",
        "separate touching objects",
        "split clumped cells",
        "break apart fused objects",
    ],
    "arivis.analysis.volume.CombineOutputs": [
        "merge object outputs",
        "combine results from different segmenters",
        "merge two segmentation results",
    ],
    "arivis.analysis.segmentation.RegionGrowing": [
        "grow regions from seeds",
        "region growing segmentation",
        "expand seeds into full cells",
        "grow objects from seed points",
    ],
    "arivis.analysis.segmentation.SeededRegionGrowing": [
        "grow cells from nuclei",
        "use nuclei as seeds for cell segmentation",
        "detect cells starting from nuclear seeds",
        "expand nuclei to cell boundaries",
    ],
    "arivis.analysis.segmentation.Ilastik": [
        "machine learning segmentation",
        "random forest segmentation",
        "pixel classification segmentation",
        "trainable segmentation",
    ],
    "arivis.analysis.filter.Ilastik": [
        "machine learning probability map",
        "random forest probability",
        "pixel classification probability",
        "generate probability map",
    ],
    "arivis.analysis.segmentation.DLSegmentationOperation": [
        "deep learning segmentation",
        "custom neural network segmentation",
        "ONNX model segmentation",
        "custom AI segmentation",
    ],
    "arivis.analysis.store.ExportObjectFeatures": [
        "export measurements",
        "save measurements to spreadsheet",
        "export object features to Excel",
        "get measurement table",
        "export statistics",
    ],
    "arivis.analysis.store.ExportLabelImages": [
        "export segmentation mask",
        "export labeled image",
        "save segmentation as image",
        "export object masks",
    ],
    "arivis.analysis.volume.ObjectClassification": [
        "classify objects with machine learning",
        "object classification",
        "categorize detected objects",
        "label object types",
    ],
    "arivis.analysis.voxel.DLReconstructionOnnxVoxelOperation": [
        "deep learning image enhancement",
        "AI image reconstruction",
        "neural network denoising",
        "deep learning super resolution",
    ],
    "arivis.analysis.volume.TraceToSegmentOperation": [
        "convert traces to segments",
        "turn neurite traces into objects",
        "convert traced neurites to 3D segments",
        "make traced filaments into segmented objects",
        "convert skeleton traces to volumetric segments",
    ],
    "arivis.analysis.volume.ObjectGrouping": [
        "create object groups",
        "group objects manually",
        "assign objects to groups",
        "organize objects into named groups",
        "create custom object categories",
    ],
    "arivis.analysis.voxel.RestrictedDistanceMap": [
        "create distance map",
        "compute distance transform",
        "generate distance map from objects",
        "measure distance from object surface",
        "distance transform image",
        "how far from the nearest object",
    ],
    "arivis.analysis.voxel.EdgeDetection": [
        "detect edges in image",
        "find image edges",
        "edge enhancement",
        "highlight boundaries in image",
        "gradient-based edge detection",
    ],
    "arivis.analysis.filter.Enhancement": [
        "enhance image contrast",
        "improve image quality",
        "Laplacian of Gaussian enhancement",
        "sharpen image features",
        "enhance spots or blobs before segmentation",
        "pre-process image for segmentation",
    ],
    "arivis.analysis.store.VolumeMeshExport": [
        "export surfaces",
        "export 3D mesh",
        "save object surfaces as OBJ",
        "export segment surfaces",
        "save 3D surface mesh",
        "export volumetric mesh",
    ],
    "arivis.analysis.volume.GroupObjectsByFeature": [
        "group objects by feature",
        "classify objects by size",
        "sort objects into bins by measurement",
        "divide objects into groups based on intensity",
        "stratify objects by volume",
        "bin objects by feature value",
    ],
    "arivis.analysis.voxel.ImageMath": [
        "image arithmetic",
        "add subtract multiply channels",
        "combine image channels mathematically",
        "image math operation",
        "channel arithmetic",
        "ratio imaging",
    ],
    "arivis.analysis.import.ImportDocumentObjects": [
        "import objects from file",
        "load objects from another document",
        "import pre-existing segmentation",
        "reuse objects from a previous analysis",
        "load segmentation from external file",
    ],
    "arivis.analysis.voxel.Invert": [
        "invert image",
        "flip intensity values",
        "negate image",
        "invert bright and dark",
        "reverse image contrast",
    ],
    "arivis.analysis.segmentation.LabelImage": [
        "segment from label image",
        "import label mask",
        "use labeled image as segmentation",
        "convert label image to objects",
        "segmentation from pre-labeled image",
    ],
    "arivis.analysis.voxel.Morphology": [
        "morphological filter",
        "erosion dilation opening closing",
        "remove small protrusions",
        "fill holes in image",
        "morphological image processing",
        "binary morphology",
    ],
    "arivis.analysis.volume.ObjectMaskOperation": [
        "mask image with objects",
        "restrict image to object regions",
        "create channel mask from objects",
        "apply object mask to image",
        "extract image intensity inside objects",
    ],
    "arivis.analysis.volume.ObjectMath": [
        "combine object populations",
        "subtract one object set from another",
        "object set operations",
        "intersect two object populations",
        "union of objects from two segmenters",
        "boolean operations on objects",
    ],
    "arivis.analysis.voxel.PythonVoxelScriptingOperation": [
        "custom python image filter",
        "write python script to process image",
        "scripted voxel operation",
        "custom image processing with python",
        "python-based channel processing",
    ],
    "arivis.analysis.volume.PythonSegmentModificationScriptingOperation": [
        "custom python object modifier",
        "write python script to modify objects",
        "scripted object manipulation",
        "custom object processing with python",
        "python object post-processing",
    ],
    "arivis.analysis.segmentation.PythonSegmentationScriptingOperation": [
        "custom python segmenter",
        "write python script to segment image",
        "scripted segmentation",
        "custom segmentation with python",
        "python-based object detection",
    ],
    "arivis.analysis.segmentation.RGBThreshold": [
        "segment by color",
        "RGB color thresholding",
        "detect colored objects",
        "segment using color channel thresholds",
        "color-based segmentation",
        "threshold RGB image",
    ],
    "arivis.analysis.volume.Morphology": [
        "morphological object operations",
        "erode or dilate objects",
        "smooth object surfaces",
        "fill holes in objects",
        "expand or shrink segmented objects",
        "object morphology post-processing",
    ],
    "arivis.analysis.voxel.ShapeDetection": [
        "detect circular shapes",
        "Hough circle detection",
        "find round structures",
        "detect spherical objects",
        "shape-based detection",
    ],
    "arivis.analysis.voxel.Threshold": [
        "threshold image voxels",
        "binarize image",
        "apply intensity cutoff to image",
        "create binary mask from image",
        "manual intensity threshold on channel",
    ],
}

# Human-readable names for operator file stems → display names
_STEM_TO_NAME = None  # lazily built


def _load_descriptions() -> dict:
    """Load the JSON operator descriptions keyed by type-id."""
    with open(DESC_JSON, encoding="utf-8") as f:
        entries = json.load(f)
    return {entry["id"]: entry for entry in entries}


def _parse_pipeline_xml(path: Path) -> ET.Element:
    """Parse a .pipeline XML file, return the root element."""
    return ET.parse(path).getroot()


def _extract_operations(root: ET.Element) -> list[dict]:
    """Extract operation dicts from a pipeline XML root."""
    ops = []
    for op in root.findall(".//operation"):
        type_id = op.get("type-id", "")
        ops.append({
            "type_id": type_id,
            "id": op.get("id", ""),
            "name": op.get("name", ""),
            "inputs_raw": (op.findtext("inputs") or "").strip(),
            "outputs_raw": (op.findtext("outputs") or "").strip(),
            "settings_el": op.find("settings"),
        })
    return ops


def _settings_to_text(settings_el) -> str:
    """Convert a <settings> element to a readable text summary."""
    if settings_el is None:
        return ""
    # Try JSON settings (text content)
    text = (settings_el.text or "").strip()
    if text:
        try:
            obj = json.loads(text)
            parts = []
            for k, v in obj.items():
                parts.append(f"  {k}: {v}")
            return "\n".join(parts)
        except json.JSONDecodeError:
            return text
    # Fall back to attribute-based settings
    parts = []
    for k, v in settings_el.attrib.items():
        parts.append(f"  {k}: {v}")
    for child in settings_el:
        child_text = (child.text or "").strip()
        if child_text:
            parts.append(f"  {child.tag}: {child_text}")
    return "\n".join(parts)


def _io_types(raw: str) -> list[str]:
    """Extract I/O data types (Channels, ObjectTags) from a raw JSON string."""
    types = []
    if not raw:
        return types
    try:
        arr = json.loads(raw)
        for item in arr:
            if isinstance(item, dict):
                for key in item:
                    if key not in types:
                        types.append(key)
    except (json.JSONDecodeError, TypeError):
        pass
    return types


def _format_params(params: list) -> str:
    """Format parameter list from the JSON description into readable text."""
    lines = []
    for param_wrapper in params:
        for name, info in param_wrapper.items():
            desc = info.get("description", "")
            ptype = info.get("type", "")
            rng = info.get("range", "")
            unit = info.get("unit", "")
            line = f"  - {name} ({ptype}): {desc}"
            if rng:
                line += f" Range: {rng}"
            if unit:
                line += f" Unit: {unit}"
            lines.append(line)
    return "\n".join(lines)


# ── Chunk Type 1: individual operator documents ──────────────────────────

def _build_usage_index(pipeline_dir: Path) -> dict[str, list[str]]:
    """Scan example pipelines to build operator_type_id → [pipeline_name] mapping."""
    usage: dict[str, list[str]] = {}
    for pfile in sorted(pipeline_dir.glob("*.pipeline")):
        pname = pfile.stem.replace("_", " ")
        try:
            root = _parse_pipeline_xml(pfile)
        except ET.ParseError:
            continue
        for op in root.findall(".//operation"):
            tid = op.get("type-id", "")
            if tid and tid not in UTILITY_OPS:
                usage.setdefault(tid, [])
                if pname not in usage[tid]:
                    usage[tid].append(pname)
    return usage


def _operator_file_to_typeid(path: Path) -> str | None:
    """Extract the main (non-utility) operator type-id from a single-operator pipeline."""
    try:
        root = _parse_pipeline_xml(path)
    except ET.ParseError:
        return None
    for op in root.findall(".//operation"):
        tid = op.get("type-id", "")
        if tid and tid not in UTILITY_OPS:
            return tid
    return None


def build_operator_documents() -> list[Document]:
    """Build Chunk Type 1 documents — one per operator."""
    desc_map = _load_descriptions()
    usage_index = _build_usage_index(PIPELINES_DIR)
    docs = []

    for pfile in sorted(OPERATORS_DIR.glob("*.pipeline")):
        type_id = _operator_file_to_typeid(pfile)
        if not type_id:
            continue

        # Read full XML for snippet
        xml_text = pfile.read_text(encoding="utf-8")

        # Extract operations for settings summary
        root = _parse_pipeline_xml(pfile)
        ops = _extract_operations(root)
        main_ops = [o for o in ops if o["type_id"] not in UTILITY_OPS]

        # Match JSON description
        desc_entry = desc_map.get(type_id)
        # Try partial match if exact match fails
        if not desc_entry:
            for did, dval in desc_map.items():
                if type_id.startswith(did) or did.startswith(type_id):
                    desc_entry = dval
                    break

        display_name = pfile.stem.replace("_", " ").replace("-", " — ")
        category = desc_entry.get("category", "unknown") if desc_entry else "unknown"
        description = desc_entry.get("description", "") if desc_entry else ""
        keywords = ", ".join(desc_entry.get("keys", [])) if desc_entry else ""
        params_text = _format_params(desc_entry.get("parameters", [])) if desc_entry else ""

        # I/O types
        accepts = []
        produces = []
        for op in main_ops:
            accepts.extend(_io_types(op["inputs_raw"]))
            produces.extend(_io_types(op["outputs_raw"]))

        # Settings summary
        settings_text = ""
        for op in main_ops:
            s = _settings_to_text(op["settings_el"])
            if s:
                settings_text += s + "\n"

        # Usage in example pipelines
        used_in = usage_index.get(type_id, [])

        content = (
            f"Operator: {display_name}\n"
            f"Type ID: {type_id}\n"
            f"Category: {category}\n"
            f"Description: {description}\n"
            f"Keywords: {keywords}\n"
            f"Accepts: {', '.join(dict.fromkeys(accepts)) or 'Channels'}\n"
            f"Produces: {', '.join(dict.fromkeys(produces)) or 'N/A'}\n"
        )
        if params_text:
            content += f"Parameters:\n{params_text}\n"
        if settings_text:
            content += f"Default Settings:\n{settings_text}\n"
        if used_in:
            content += f"Used in example pipelines: {', '.join(used_in)}\n"

        # Append use-case phrases so semantic search matches everyday language
        use_cases = USE_CASE_PHRASES.get(type_id, [])
        if use_cases:
            content += f"Common use cases: {'; '.join(use_cases)}\n"

        content += f"\nReference XML:\n{xml_text}\n"

        docs.append(Document(
            page_content=content,
            metadata={
                "source_type": "operator",
                "operator_type_id": type_id,
                "category": category,
                "source_file": pfile.name,
                "display_name": display_name,
            },
        ))

    return docs


# ── Chunk Type 2: example pipeline documents ────────────────────────────

def build_pipeline_documents() -> list[Document]:
    """Build Chunk Type 2 documents — one per example pipeline."""
    docs = []

    for pfile in sorted(PIPELINES_DIR.glob("*.pipeline")):
        xml_text = pfile.read_text(encoding="utf-8")
        try:
            root = _parse_pipeline_xml(pfile)
        except ET.ParseError:
            continue

        pipeline_name = pfile.stem.replace("_", " ")
        description = root.get("description", "")

        # Extract operator sequence
        ops = _extract_operations(root)
        steps = []
        for i, op in enumerate(ops, 1):
            name = op["name"] or op["type_id"].split(".")[-1]
            steps.append(f"  {i}. {name} ({op['type_id']})")

        # Identify operator type-ids used (non-utility)
        operator_ids = [
            op["type_id"] for op in ops if op["type_id"] not in UTILITY_OPS
        ]

        content = (
            f"Pipeline: {pipeline_name}\n"
            f"Description: {description}\n"
            f"Operators used: {', '.join(operator_ids)}\n"
            f"Workflow steps:\n" + "\n".join(steps) + "\n"
            f"\nFull XML:\n{xml_text}\n"
        )

        docs.append(Document(
            page_content=content,
            metadata={
                "source_type": "example_pipeline",
                "source_file": pfile.name,
                "display_name": pipeline_name,
            },
        ))

    return docs


# ── Chunk Type 3: PDF manual chunks ─────────────────────────────────────

def build_pdf_documents() -> list[Document]:
    """Build Chunk Type 3 documents — chunked pages from the arivis Help PDF."""
    import fitz  # PyMuPDF

    if not PDF_PATH.exists():
        print(f"[ingest] PDF not found at {PDF_PATH}, skipping.")
        return []

    doc = fitz.open(str(PDF_PATH))
    full_text_pages: list[tuple[int, str]] = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text")
        if text.strip():
            full_text_pages.append((page_num + 1, text))
    doc.close()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    docs = []
    for page_num, text in full_text_pages:
        chunks = splitter.split_text(text)
        for i, chunk in enumerate(chunks):
            docs.append(Document(
                page_content=chunk,
                metadata={
                    "source_type": "manual",
                    "page_number": page_num,
                    "chunk_index": i,
                    "source_file": PDF_PATH.name,
                },
            ))

    return docs


# ── Main entry point ────────────────────────────────────────────────────

def build_documents() -> list[Document]:
    """Build all document chunks for the vector store."""
    print("[ingest] Building operator documents...")
    operator_docs = build_operator_documents()
    print(f"[ingest]   → {len(operator_docs)} operator documents")

    print("[ingest] Building example pipeline documents...")
    pipeline_docs = build_pipeline_documents()
    print(f"[ingest]   → {len(pipeline_docs)} pipeline documents")

    print("[ingest] Building PDF manual documents...")
    pdf_docs = build_pdf_documents()
    print(f"[ingest]   → {len(pdf_docs)} manual chunks")

    all_docs = operator_docs + pipeline_docs + pdf_docs
    print(f"[ingest] Total: {len(all_docs)} documents")
    return all_docs


if __name__ == "__main__":
    documents = build_documents()
    print(f"\nSample operator doc:\n{documents[0].page_content[:500]}")
