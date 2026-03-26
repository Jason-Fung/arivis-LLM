"""
Deterministic pipeline generator for arivis Pro.

Instead of letting the LLM write raw XML (which leads to hallucinated type-ids
and broken wiring), this module:

1. Loads operator templates from the actual .pipeline files
2. Classifies each operator's I/O type (channels→channels, channels→objects, etc.)
3. Assembles a complete pipeline from a simple list of operator names
4. Handles all ID wiring, terminal nodes, and XML structure automatically

The LLM only needs to output a structured plan like:
    ["Denoising", "Blob Finder", "Object Feature Filter"]
and this module produces valid XML that arivis Pro can import.
"""

from __future__ import annotations

import json
import copy
import re
from enum import Enum
from pathlib import Path
from xml.etree import ElementTree as ET
from datetime import datetime, timezone

# ── Paths ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
OPERATORS_DIR = ROOT / "dataset" / "individual-operators"
OUTPUT_DIR = ROOT / "generated_pipelines"
OUTPUT_DIR.mkdir(exist_ok=True)

# Utility type-ids that we handle specially (not user-selectable operators)
UTILITY_TYPE_IDS = {
    "arivis.analysis.selection",
    "arivis.analysis.voxelresult",
    "arivis.analysis.store.StoreObjects",
    "arivis.analysis.endOfPipeline",
}


# ── Operator catalogue (Op enum) ─────────────────────────────────────────

class Op(str, Enum):
    """All supported arivis pipeline operators, keyed by their type-id."""

    # Image-processing (channel → channel)
    BACKGROUND_CORRECTION   = "arivis.analysis.voxel.BackgroundCorrection"
    DENOISING               = "arivis.analysis.voxel.Denoising"
    EDGE_DETECTION          = "arivis.analysis.voxel.EdgeDetection"
    IMAGE_MATH              = "arivis.analysis.voxel.ImageMath"
    INVERT                  = "arivis.analysis.voxel.Invert"
    MEMBRANE_DETECTION      = "arivis.analysis.voxel.MembraneDetection"
    MORPHOLOGY_FILTER       = "arivis.analysis.voxel.Morphology"
    NORMALIZATION           = "arivis.analysis.voxel.Normalization"
    PYTHON_IMAGE_FILTER     = "arivis.analysis.voxel.PythonVoxelScriptingOperation"
    DISTANCE_MAP            = "arivis.analysis.voxel.RestrictedDistanceMap"
    SHAPE_DETECTION         = "arivis.analysis.voxel.ShapeDetection"
    THRESHOLD_FILTER        = "arivis.analysis.voxel.Threshold"
    ENHANCEMENT_FILTER      = "arivis.analysis.filter.Enhancement"
    DL_RECONSTRUCTION       = "arivis.analysis.voxel.DLReconstructionOnnxVoxelOperation"

    # Segmentation (channel → objects)
    BLOB_FINDER             = "arivis.analysis.segmentation.BlobFinder"
    CELLPOSE_SEGMENTER      = "arivis.analysis.segmentation.CellposeSegmentationOperation"
    DL_SEGMENTER            = "arivis.analysis.segmentation.DLSegmentationOperation"
    INTENSITY_THRESHOLD_SEG = "arivis.analysis.segmentation.IntensityThreshold"
    LABELED_IMAGE_SEG       = "arivis.analysis.segmentation.LabelImage"
    MEMBRANE_SEG            = "arivis.analysis.segmentation.MembraneWatershed"
    NEURON_TRACER           = "arivis.analysis.segmentation.NeuronTracer"
    PYTHON_SEGMENTER        = "arivis.analysis.segmentation.PythonSegmentationScriptingOperation"
    RGB_THRESHOLD_SEG       = "arivis.analysis.segmentation.RGBThreshold"
    REGION_GROWING          = "arivis.analysis.segmentation.RegionGrowing"
    SEEDED_REGION_GROWING   = "arivis.analysis.segmentation.SeededRegionGrowing"
    WATERSHED               = "arivis.analysis.segmentation.SimpleWatershed"
    ML_SEGMENTER            = "arivis.analysis.segmentation.Ilastik"
    ML_PROBABILITY          = "arivis.analysis.filter.Ilastik"

    # Object manipulation (objects → objects)
    COMBINE_OUTPUTS         = "arivis.analysis.volume.CombineOutputs"
    COMPARTMENTS            = "arivis.analysis.volume.Compartmentalization"
    DISTANCES               = "arivis.analysis.volume.Distances"
    OBJECT_FEATURE_FILTER   = "arivis.analysis.volume.FeatureFilter"
    GROUP_BY_FEATURE        = "arivis.analysis.volume.GroupObjectsByFeature"
    SEGMENT_MORPHOLOGY      = "arivis.analysis.volume.Morphology"
    NEURON_TRACER_FROM_BODY = "arivis.analysis.volume.NeuronTracerFromCellBody"
    ML_OBJ_CLASSIFIER       = "arivis.analysis.volume.ObjectClassification"
    OBJECT_GROUPING         = "arivis.analysis.volume.ObjectGrouping"
    OBJECT_MASK             = "arivis.analysis.volume.ObjectMaskOperation"
    OBJECT_MATH             = "arivis.analysis.volume.ObjectMath"
    SPLITTING               = "arivis.analysis.volume.ObjectSplit"
    PYTHON_OBJ_MODIFIER     = "arivis.analysis.volume.PythonSegmentModificationScriptingOperation"
    SPINE_TRACER            = "arivis.analysis.volume.SpineTracer"
    TOUCHING_EDGE_FILTER    = "arivis.analysis.volume.TouchingEdgeFilter"
    CONVERT_TRACES          = "arivis.analysis.volume.TraceToSegmentOperation1"

    # Tracking
    TRACKING                = "arivis.analysis.tracking.Tracking"

    # Import / Export
    IMPORT_OBJECTS          = "arivis.analysis.import.ImportDocumentObjects"
    EXPORT_FEATURES         = "arivis.analysis.store.ExportObjectFeatures"
    EXPORT_LABEL_IMAGES     = "arivis.analysis.store.ExportLabelImages"
    EXPORT_SURFACES         = "arivis.analysis.store.VolumeMeshExport"


# ── Keyword map: LLM text → Op ───────────────────────────────────────────
# Maps lowercase phrases the LLM might write → canonical Op enum value.
# Checked before fuzzy template matching so resolution is deterministic.

_KEYWORD_MAP: dict[str, Op] = {
    "background correction":             Op.BACKGROUND_CORRECTION,
    "denoising":                         Op.DENOISING,
    "denoise":                           Op.DENOISING,
    "normalization":                     Op.NORMALIZATION,
    "normalize":                         Op.NORMALIZATION,
    "membrane detection":                Op.MEMBRANE_DETECTION,
    "enhancement filter":                Op.ENHANCEMENT_FILTER,
    "enhancement":                       Op.ENHANCEMENT_FILTER,
    "morphology filter":                 Op.MORPHOLOGY_FILTER,
    "threshold filter":                  Op.THRESHOLD_FILTER,
    "edge detection":                    Op.EDGE_DETECTION,
    "invert":                            Op.INVERT,
    "image math":                        Op.IMAGE_MATH,
    "distance map":                      Op.DISTANCE_MAP,
    "shape detection":                   Op.SHAPE_DETECTION,
    "deep learning reconstruction":      Op.DL_RECONSTRUCTION,
    "blob finder":                       Op.BLOB_FINDER,
    "cellpose":                          Op.CELLPOSE_SEGMENTER,
    "cellpose-based segmenter":          Op.CELLPOSE_SEGMENTER,
    "cellpose segmenter":                Op.CELLPOSE_SEGMENTER,
    "deep learning segmenter":           Op.DL_SEGMENTER,
    "intensity threshold segmenter":     Op.INTENSITY_THRESHOLD_SEG,
    "intensity threshold":               Op.INTENSITY_THRESHOLD_SEG,
    "labeled image segmenter":           Op.LABELED_IMAGE_SEG,
    "membrane-based segmenter":          Op.MEMBRANE_SEG,
    "membrane based segmenter":          Op.MEMBRANE_SEG,
    "membrane segmenter":                Op.MEMBRANE_SEG,
    "membrane watershed":                Op.MEMBRANE_SEG,
    "neuron tracer":                     Op.NEURON_TRACER,
    "python segmenter":                  Op.PYTHON_SEGMENTER,
    "rgb threshold segmenter":           Op.RGB_THRESHOLD_SEG,
    "rgb threshold":                     Op.RGB_THRESHOLD_SEG,
    "region growing":                    Op.REGION_GROWING,
    "seeded region growing":             Op.SEEDED_REGION_GROWING,
    "watershed":                         Op.WATERSHED,
    "machine learning segmenter":        Op.ML_SEGMENTER,
    "machine learning probability":      Op.ML_PROBABILITY,
    "ml probability":                    Op.ML_PROBABILITY,
    "machine learning probability map":  Op.ML_PROBABILITY,
    "combine outputs":                   Op.COMBINE_OUTPUTS,
    "combine object outputs":            Op.COMBINE_OUTPUTS,
    "compartments":                      Op.COMPARTMENTS,
    "compartmentalization":              Op.COMPARTMENTS,
    "distances":                         Op.DISTANCES,
    "object feature filter":             Op.OBJECT_FEATURE_FILTER,
    "feature filter":                    Op.OBJECT_FEATURE_FILTER,
    "group objects by feature":          Op.GROUP_BY_FEATURE,
    "group by feature":                  Op.GROUP_BY_FEATURE,
    "segment morphology":                Op.SEGMENT_MORPHOLOGY,
    "neuron tracer from cell body":      Op.NEURON_TRACER_FROM_BODY,
    "ml object classifier":              Op.ML_OBJ_CLASSIFIER,
    "machine learning object classifier": Op.ML_OBJ_CLASSIFIER,
    "create object groups":              Op.OBJECT_GROUPING,
    "object grouping":                   Op.OBJECT_GROUPING,
    "object mask":                       Op.OBJECT_MASK,
    "object math":                       Op.OBJECT_MATH,
    "splitting":                         Op.SPLITTING,
    "python object modifier":            Op.PYTHON_OBJ_MODIFIER,
    "spine tracer":                      Op.SPINE_TRACER,
    "touching edge filter":              Op.TOUCHING_EDGE_FILTER,
    "convert traces to segments":        Op.CONVERT_TRACES,
    "tracking":                          Op.TRACKING,
    "import document objects":           Op.IMPORT_OBJECTS,
    "export object features":            Op.EXPORT_FEATURES,
    "export segments to labeled images": Op.EXPORT_LABEL_IMAGES,
    "export surfaces":                   Op.EXPORT_SURFACES,
}


# ── Default settings per operator type-id ─────────────────────────────────────
# These are generic placeholder defaults (not user-specific values from template
# files). They are used in preference to settings_raw so that generated pipelines
# contain sensible starting-point values that the user can then tune in arivis.

_DEFAULT_SETTINGS: dict[str, dict] = {
    Op.BACKGROUND_CORRECTION: {
        "CorrectionMethod": "Automatic",
        "ConstantInput": True,
        "BackgroundCorrectionAveragingMode": "MeanOverPlanesAndFrames",
        "ThresholdType": "Otsu",
        "Threshold": 0.0,
        "BlurDiameter": 1.0,
        "ImageSetStrId": None,
        "SubtractionMethod": "PreserveBright",
        "MorphologyMethod": "Opening",
        "MorphologyRadius": 1.0,
        "MorphologyShape": "Ball",
    },
    Op.DENOISING: {
        "Method": "DiscreteGaussian",
        "PerformPlaneWise": False,
        "Diameter": 1.0,
        "IntensityRange": 65535.0,
        "Strength": 1.0,
        "Rank": 0.5,
        "StrengthPercentage": 1.0,
        "OutputMode": "TempDocument",
        "OutputFilePath": "",
        "CreateNewChannels": False,
    },
    Op.NORMALIZATION: {
        "NormalizationMode": "LinearStretching",
        "PerformPlaneWise": False,
        "ClipLow": 0.01,
        "ClipHigh": 0.01,
        "OutputMode": "TempDocument",
        "OutputFilePath": "",
        "CreateNewChannels": False,
    },
    Op.MEMBRANE_DETECTION: {
        "Method": "GaussianGradient",
        "Diameter": 1.0,
        "OutputMode": "TempDocument",
        "OutputFilePath": "",
        "CreateNewChannels": False,
    },
    Op.ENHANCEMENT_FILTER: {
        "Filter": "GaussianLaplace",
        "Diameter": 1.0,
        "OutputMode": "TempDocument",
        "OutputFilePath": "",
        "CreateNewChannels": False,
    },
    Op.MORPHOLOGY_FILTER: {
        "Method": "Erosion",
        "Radius": 1.0,
        "Shape": "Ball",
        "PerformPlaneWise": False,
        "OutputMode": "TempDocument",
        "OutputFilePath": "",
        "CreateNewChannels": False,
    },
    Op.THRESHOLD_FILTER: {
        "ThresholdMode": "Manual",
        "Threshold": 0.5,
        "PerformPlaneWise": False,
        "OutputMode": "TempDocument",
        "OutputFilePath": "",
        "CreateNewChannels": False,
    },
    Op.INVERT: {
        "OutputMode": "TempDocument",
        "OutputFilePath": "",
        "CreateNewChannels": False,
    },
    Op.EDGE_DETECTION: {
        "Method": "GaussianGradient",
        "Diameter": 1.0,
        "OutputMode": "TempDocument",
        "OutputFilePath": "",
        "CreateNewChannels": False,
    },
    Op.IMAGE_MATH: {
        "Operation": "Add",
        "Operand": 0.0,
        "OutputMode": "TempDocument",
        "OutputFilePath": "",
        "CreateNewChannels": False,
    },
    Op.DISTANCE_MAP: {
        "MaximumDistance": 10.0,
        "OutputMode": "TempDocument",
        "OutputFilePath": "",
        "CreateNewChannels": False,
    },
    Op.SHAPE_DETECTION: {
        "Method": "Hough",
        "MinRadius": 1.0,
        "MaxRadius": 10.0,
        "Threshold": 0.5,
        "OutputMode": "TempDocument",
        "OutputFilePath": "",
        "CreateNewChannels": False,
    },
    Op.DL_RECONSTRUCTION: {
        "ModelFilePath": "",
        "OutputMode": "TempDocument",
        "OutputFilePath": "",
        "CreateNewChannels": False,
    },
    Op.BLOB_FINDER: {
        "Diameter": 5.0,
        "Level": 0.04,
        "Threshold": 0.2,
        "Normalization": "FirstTimePointGlobal",
        "Minimum": 0.0,
        "Maximum": 0.0,
        "PerformPlaneWise": False,
        "Connectivity": "FullXY",
        "AllowHoles": False,
        "ObjectNamePattern": "$t #$I ($o)",
        "UseExponentialNormalization": True,
    },
    Op.CELLPOSE_SEGMENTER: {
        "Model": "CP",
        "ExternalModelFilePath": None,
        "DiameterActive": False,
        "UseOptimizedBorderOverlap": True,
        "Diameter": 30.0,
        "LowerQuantile": 0.01,
        "UpperQuantile": 0.99,
        "FlowThreshold": 0.4,
        "ProbabilityThreshold": 0.0,
        "MinSizeFilterActive": True,
        "MinSize": {"Value": 100.0, "Type": 1},
        "PerformPlaneWise": True,
        "Connectivity": "FullXY",
        "AllowHoles": False,
        "ObjectNamePattern": "$t #$I ($o)",
        "SmoothNetworkOutput": True,
        "SmoothNetworkOutputSigma": 2.4,
        "UseFlowThreshold": True,
    },
    Op.MEMBRANE_SEG: {
        "ObjectNamePattern": "$t #$I ($o)",
        "Connectivity": "FullXY",
        "PerformPlaneWise": False,
        "AllowHoles": False,
        "Threshold": 127.5,
        "Level": 0.25,
        "MaximumObjectSize": {"Value": 1e12, "Type": 1},
    },
    Op.INTENSITY_THRESHOLD_SEG: {
        "ThresholdMode": "Otsu",
        "Threshold": 0.5,
        "MinSizeFilterActive": True,
        "MinSize": {"Value": 10.0, "Type": 1},
        "Connectivity": "FullXY",
        "AllowHoles": False,
        "ObjectNamePattern": "$t #$I ($o)",
    },
    Op.WATERSHED: {
        "Level": 0.5,
        "MinSizeFilterActive": True,
        "MinSize": {"Value": 10.0, "Type": 1},
        "Connectivity": "FullXY",
        "AllowHoles": False,
        "ObjectNamePattern": "$t #$I ($o)",
    },
    Op.SEEDED_REGION_GROWING: {
        "Level": 0.5,
        "Connectivity": "FullXY",
        "AllowHoles": False,
        "ObjectNamePattern": "$t #$I ($o)",
    },
    Op.REGION_GROWING: {
        "Level": 0.5,
        "MinSizeFilterActive": False,
        "MinSize": {"Value": 10.0, "Type": 1},
        "Connectivity": "FullXY",
        "AllowHoles": False,
        "ObjectNamePattern": "$t #$I ($o)",
    },
    Op.DL_SEGMENTER: {
        "ModelFilePath": "",
        "PerformPlaneWise": False,
        "MinSizeFilterActive": True,
        "MinSize": {"Value": 10.0, "Type": 1},
        "Connectivity": "FullXY",
        "AllowHoles": False,
        "ObjectNamePattern": "$t #$I ($o)",
    },
    Op.ML_SEGMENTER: {
        "ProjectFilePath": "",
        "PerformPlaneWise": False,
        "MinSizeFilterActive": True,
        "MinSize": {"Value": 10.0, "Type": 1},
        "Connectivity": "FullXY",
        "AllowHoles": False,
        "ObjectNamePattern": "$t #$I ($o)",
    },
    Op.ML_PROBABILITY: {
        "ProjectFilePath": "",
        "PerformPlaneWise": False,
        "OutputMode": "TempDocument",
        "OutputFilePath": "",
        "CreateNewChannels": False,
    },
    Op.LABELED_IMAGE_SEG: {
        "ObjectNamePattern": "$t #$I ($o)",
        "LabelChannel": 1,
        "MinSizeFilterActive": False,
        "MinSize": {"Value": 10.0, "Type": 1},
    },
    Op.RGB_THRESHOLD_SEG: {
        "ObjectNamePattern": "$t #$I ($o)",
        "Connectivity": "FullXY",
        "AllowHoles": False,
        "MinSizeFilterActive": False,
        "MinSize": {"Value": 10.0, "Type": 1},
    },
    Op.OBJECT_FEATURE_FILTER: {
        "FilterParts": [
            {
                "Mode": 0,
                "Feature1": {"FeatureId": "arivis.analysis.features.volume", "ValueIndex": 0},
                "Feature2": None,
                "Comparison": 1,
                "CompareValue1": 1e-19,
                "CompareValue2": 1.0,
                "CompareString": "",
            }
        ]
    },
    Op.TOUCHING_EDGE_FILTER: {"FilterParts": []},
    Op.COMPARTMENTS: {
        "NodeLevels": [1, 2],
        "NodeSettings": [
            {
                "ProvideAsFilteredOutputForParent": False,
                "FilteredOutputForParentName": " with ",
                "Modes": 3,
                "Overlap": 0.0,
                "MaximumDistance": 0.0,
                "ProvideAsOutput": False,
                "OutputName": "",
                "ProvideOverlapAsFeature": False,
                "ProvideDistanceAsFeature": False,
                "ProvideModeTags": False,
            },
            {
                "ProvideAsFilteredOutputForParent": False,
                "FilteredOutputForParentName": " with ",
                "Modes": 3,
                "Overlap": 0.0,
                "MaximumDistance": 0.0,
                "ProvideAsOutput": False,
                "OutputName": " in ",
                "ProvideOverlapAsFeature": False,
                "ProvideDistanceAsFeature": False,
                "ProvideModeTags": False,
            },
        ],
    },
    Op.TRACKING: {
        "MaximumSpeed": 10.0,
        "MaximumGap": 1,
        "TrackingMode": "NearestNeighbor",
    },
    Op.SPLITTING: {
        "Method": "Watershed",
        "MinSizeFilterActive": False,
        "MinSize": {"Value": 10.0, "Type": 1},
    },
    Op.SEGMENT_MORPHOLOGY: {"Operations": []},
    Op.DISTANCES: {
        "Mode": "ClosestSurface",
        "MaximumDistance": 10.0,
    },
    Op.OBJECT_MASK: {
        "MaskMode": "Inside",
        "Dilation": 0.0,
    },
    Op.NEURON_TRACER: {
        "ObjectNamePattern": "$t #$I ($o)",
        "Threshold": 0.25,
        "MinimumSeedSize": {"Value": 10.0, "Type": 1},
    },
    Op.SPINE_TRACER: {
        "MaximumSpineLength": 5.0,
        "MinimumSpineVolume": {"Value": 0.1, "Type": 1},
    },
    Op.NEURON_TRACER_FROM_BODY: {
        "ObjectNamePattern": "$t #$I ($o)",
        "Threshold": 0.25,
    },
    Op.COMBINE_OUTPUTS: {
        "MergeMode": "Union",
        "ObjectNamePattern": "$t #$I ($o)",
    },
    Op.OBJECT_MATH: {
        "Operation": "Union",
        "ObjectNamePattern": "$t #$I ($o)",
    },
    Op.GROUP_BY_FEATURE: {
        "FeatureId": "arivis.analysis.features.volume",
        "GroupCount": 3,
    },
    Op.OBJECT_GROUPING: {"Groups": []},
    Op.CONVERT_TRACES: {
        "ObjectNamePattern": "$t #$I ($o)",
        "SegmentDiameter": 1.0,
    },
    Op.PYTHON_IMAGE_FILTER: {
        "Script": "",
        "OutputMode": "TempDocument",
        "OutputFilePath": "",
        "CreateNewChannels": False,
    },
    Op.PYTHON_SEGMENTER: {
        "Script": "",
        "ObjectNamePattern": "$t #$I ($o)",
    },
    Op.PYTHON_OBJ_MODIFIER: {"Script": ""},
    Op.ML_OBJ_CLASSIFIER: {"ProjectFilePath": ""},
    Op.IMPORT_OBJECTS: {
        "FilePath": "",
        "TagName": "",
    },
    Op.EXPORT_FEATURES: {
        "FilePath": "",
        "Format": "CSV",
        "FeatureIds": [],
    },
    Op.EXPORT_LABEL_IMAGES: {
        "FilePath": "",
        "OutputMode": "Separate",
    },
    Op.EXPORT_SURFACES: {
        "FilePath": "",
        "Format": "OBJ",
        "Scale": 1.0,
    },
}

def parse_ops_from_text(text: str) -> list[str]:
    """Extract an ordered list of operator display-name strings from LLM text.

    Scans each line for known keyword phrases (longest match wins).
    Returns display names suitable for passing to generate_pipeline().
    Deduplicates: each operator appears at most once.
    """
    text_lower = text.lower()
    found: list[str] = []
    seen: set[str] = set()

    for line in text_lower.splitlines():
        best_op: Op | None = None
        best_len = 0
        for keyword, op in _KEYWORD_MAP.items():
            if keyword in line and len(keyword) > best_len:
                best_op = op
                best_len = len(keyword)
        if best_op is not None and best_op.value not in seen:
            # Return the canonical display name from the templates if loaded,
            # else fall back to the Op enum's type-id (resolve_operator handles both)
            found.append(best_op.value)
            seen.add(best_op.value)

    return found


# ── I/O categories ───────────────────────────────────────────────────────
# Determined by parsing each operator's template inputs/outputs.
#
#   "channel_to_channel"  — preprocessing filters (Denoising, Normalization, etc.)
#   "channel_to_object"   — segmenters (Blob Finder, Cellpose, Watershed, etc.)
#   "object_to_object"    — object manipulation (Feature Filter, Splitting, etc.)
#   "dual_to_object"      — needs both objects + channels (Neuron Tracer, Region Growing)
#   "dual_to_channel"     — needs both objects + channels, outputs channels (Object Mask)
#   "object_to_none"      — export operators (Export Features, Export Surfaces, etc.)


class OperatorTemplate:
    """Parsed template for a single arivis operator."""

    def __init__(
        self,
        display_name: str,
        type_id: str,
        instance_id: str,
        inputs_raw: str,
        outputs_raw: str,
        settings_raw: str,
        io_category: str,
        source_file: str,
    ):
        self.display_name = display_name
        self.type_id = type_id
        self.instance_id = instance_id
        self.inputs_raw = inputs_raw
        self.outputs_raw = outputs_raw
        self.settings_raw = settings_raw
        self.io_category = io_category
        self.source_file = source_file

    def __repr__(self):
        return f"OperatorTemplate({self.display_name!r}, {self.io_category})"


# ── Template loading ─────────────────────────────────────────────────────

def _classify_io(inputs_raw: str, outputs_raw: str) -> str:
    """Classify an operator's I/O category from its raw JSON strings."""
    has_channel_input = False
    has_object_input = False
    has_channel_output = False
    has_object_output = False

    # Parse inputs
    try:
        inputs = json.loads(inputs_raw) if inputs_raw else []
        for slot in inputs:
            if isinstance(slot, dict):
                if "Channels" in slot and slot["Channels"]:
                    has_channel_input = True
                if "ObjectTags" in slot:
                    has_object_input = True
    except (json.JSONDecodeError, TypeError):
        pass

    # Parse outputs
    try:
        outputs = json.loads(outputs_raw) if outputs_raw else []
        for slot in outputs:
            if isinstance(slot, dict):
                if "Channels" in slot and slot["Channels"]:
                    has_channel_output = True
                if "ObjectTags" in slot and slot["ObjectTags"]:
                    has_object_output = True
    except (json.JSONDecodeError, TypeError):
        pass

    # Classify
    if has_channel_input and has_object_input and has_channel_output:
        return "dual_to_channel"
    if has_channel_input and has_object_input and has_object_output:
        return "dual_to_object"
    if has_channel_input and has_object_input:
        return "dual_to_object"  # outputs may be empty {} pass-through
    if has_channel_input and has_channel_output:
        return "channel_to_channel"
    if has_channel_input and has_object_output:
        return "channel_to_object"
    if has_channel_input and not has_object_output and not has_channel_output:
        # Channel input, no explicit typed output (e.g., some segmenters with [{}])
        return "channel_to_object"
    if has_object_input and has_object_output:
        return "object_to_object"
    if has_object_input and not has_channel_output and not has_object_output:
        return "object_to_object"  # pass-through like FeatureFilter, Tracking

    return "object_to_object"  # safe default


def load_operator_templates(operators_dir: Path = OPERATORS_DIR) -> dict[str, OperatorTemplate]:
    """Load all operator templates from .pipeline files.

    Returns a dict keyed by both display_name (e.g., "Blob Finder") and
    type_id (e.g., "arivis.analysis.segmentation.BlobFinder").
    """
    templates: dict[str, OperatorTemplate] = {}

    for pfile in sorted(operators_dir.glob("*.pipeline")):
        try:
            tree = ET.parse(pfile)
        except ET.ParseError:
            continue

        root = tree.getroot()
        for op in root.findall(".//operation"):
            type_id = op.get("type-id", "")
            if not type_id or type_id in UTILITY_TYPE_IDS:
                continue

            instance_id = op.get("id", "")
            display_name = op.get("name", "")

            # Extract raw I/O and settings
            inputs_el = op.find("inputs")
            outputs_el = op.find("outputs")
            settings_el = op.find("settings")

            inputs_raw = (inputs_el.text or "").strip() if inputs_el is not None else ""
            outputs_raw = (outputs_el.text or "").strip() if outputs_el is not None else ""

            # Settings: could be text content (JSON) or child elements
            if settings_el is not None:
                settings_raw = (settings_el.text or "").strip()
                if not settings_raw:
                    settings_raw = "{}"
            else:
                settings_raw = "{}"

            io_category = _classify_io(inputs_raw, outputs_raw)

            tmpl = OperatorTemplate(
                display_name=display_name,
                type_id=type_id,
                instance_id=instance_id,
                inputs_raw=inputs_raw,
                outputs_raw=outputs_raw,
                settings_raw=settings_raw,
                io_category=io_category,
                source_file=pfile.name,
            )

            # Index by display name (primary lookup)
            if display_name:
                templates[display_name] = tmpl
            # Also index by type-id for fallback lookup
            templates[type_id] = tmpl

            # Index by file stem as well (e.g., "Blob_Finder" → "Blob Finder")
            stem_name = pfile.stem.replace("_", " ").replace("-", " — ")
            if stem_name not in templates:
                templates[stem_name] = tmpl

    return templates


# ── Singleton cache ──────────────────────────────────────────────────────
_templates_cache: dict[str, OperatorTemplate] | None = None


def get_templates() -> dict[str, OperatorTemplate]:
    """Get or lazily load the operator templates."""
    global _templates_cache
    if _templates_cache is None:
        _templates_cache = load_operator_templates()
    return _templates_cache


def resolve_operator(name: str | "Op") -> OperatorTemplate | None:
    """Resolve an operator by Op enum, keyword phrase, display name, or type-id.

    Resolution order (first match wins):
      1. Op enum instance → look up by type-id
      2. _KEYWORD_MAP phrase (LLM-friendly strings) → type-id → template
      3. Exact key match in templates dict
      4. Case-insensitive key match
      5. Fuzzy partial match
    """
    templates = get_templates()

    # 1. Op enum instance
    if isinstance(name, Op):
        return templates.get(name.value)

    name_lower = name.lower().strip()

    # 2. Keyword map (most reliable for LLM-generated text)
    if name_lower in _KEYWORD_MAP:
        type_id = _KEYWORD_MAP[name_lower].value
        tmpl = templates.get(type_id)
        if tmpl:
            return tmpl

    # 3. Exact match (handles display names + type-ids directly)
    if name in templates:
        return templates[name]

    # 4. Case-insensitive match
    for key, tmpl in templates.items():
        if key.lower() == name_lower:
            return tmpl

    # 5. Fuzzy: partial match
    for key, tmpl in templates.items():
        if name_lower in key.lower() or key.lower() in name_lower:
            return tmpl

    return None


# ── Pipeline assembly ────────────────────────────────────────────────────

def _make_selection_node(num_channels: int = 1) -> str:
    """Generate the XML for the selection (input) operation."""
    channels = []
    for i in range(num_channels):
        ch_name = f"Channel #{i + 1}" if num_channels > 1 else "Channel #1"
        channels.append(
            f'{{"v":1,"id":"arivis.analysis.selection1.0.{i}",'
            f'"p":null,"n":"{ch_name}","a":true}}'
        )
    channels_json = ",".join(channels)

    return (
        f'    <operation type-id="arivis.analysis.selection" id="arivis.analysis.selection1">\n'
        f'      <outputs>[{{"Channels":[{channels_json}]}},'
        f'{{"Channels":[]}},{{"ObjectTags":[]}}]</outputs>\n'
        f'      <settings>{{"FilePath":"","ImageSetId":"0",'
        f'"PixelSize":{{"X":1.0,"Y":1.0,"Z":1.0}},'
        f'"PixelType":"UInt16","ChannelCount":{num_channels},'
        f'"Bounds":{{"X1":0,"X2":511,"Y1":0,"Y2":511,"Z1":0,"Z2":0,"T1":0,"T2":0}},'
        f'"FullBounds":{{"X1":0,"X2":511,"Y1":0,"Y2":511,"Z1":0,"Z2":0,"T1":0,"T2":0}},'
        f'"Channels":"{";".join(str(i+1) for i in range(num_channels))}",'
        f'"SelectionHint":"CurrentImageSet","Scaling":1.0,'
        f'"ScalingIncludeZ":true,"CropInputData":false,"LegacyMode":false}}</settings>\n'
        f'    </operation>'
    )


def _make_voxelresult_node(upstream_channel_id: str, channel_name: str = "Channel #1") -> str:
    """Generate the voxelresult terminal node for preprocessing pipelines."""
    return (
        f'    <operation type-id="arivis.analysis.voxelresult" id="arivis.analysis.voxelresult1">\n'
        f'      <inputs>[{{"Channels":[{{"v":1,"id":"{upstream_channel_id}"}}]}}]</inputs>\n'
        f'      <outputs>[{{"Channels":[{{"v":1,"id":"arivis.analysis.voxelresult1.0.0",'
        f'"p":"{upstream_channel_id}","n":"{channel_name}","a":true}}]}},{{}}]</outputs>\n'
        f'      <settings>{{"OutputMode":"TempDocument","UseAsObjectTarget":false,'
        f'"AutoChannels":true,"UseCustomChannelNames":false,'
        f'"OutputFilePath":"","OutputImageSetName":""}}</settings>\n'
        f'    </operation>'
    )


def _make_store_objects_node(tags_to_delete: list[str] | None = None) -> str:
    """Generate the StoreObjects terminal node."""
    tags_json = json.dumps(tags_to_delete) if tags_to_delete else "null"
    return (
        f'    <operation type-id="arivis.analysis.store.StoreObjects" '
        f'id="arivis.analysis.store.StoreObjects1">\n'
        f'      <inputs>[{{}}]</inputs>\n'
        f'      <settings>{{"NamePattern":"$n","TagPattern":"$n",'
        f'"TagsToAdd":null,"TagsToDelete":{tags_json},'
        f'"PreserveAllTags":false,"MeshSegments":false,"KeepOnUndo":false}}</settings>\n'
        f'    </operation>'
    )


def _make_end_node() -> str:
    """Generate the endOfPipeline node."""
    return (
        '    <operation type-id="arivis.analysis.endOfPipeline" '
        'id="arivis.analysis.endOfPipeline1">\n'
        '      <settings />\n'
        '    </operation>'
    )


def _build_operator_xml(
    tmpl: OperatorTemplate,
    instance_num: int,
    current_channel_id: str,
    channel_name: str = "Channel #1",
    all_object_ids: list[str] | None = None,
) -> tuple[str, str | None, str | None]:
    """Build an <operation> XML element from a template, wired to upstream data.

    Args:
        tmpl: The operator template to instantiate.
        instance_num: Instance number for unique id generation.
        current_channel_id: The upstream channel ID to wire into.
        channel_name: The channel display name to propagate.
        all_object_ids: All object-tag IDs produced so far (for multi-input operators).

    Returns:
        (xml_string, new_channel_id_or_None, new_object_tag_id_or_None)
    """
    # Build the unique instance id
    op_id = f"{tmpl.type_id}{instance_num}"
    new_channel_id = None
    new_object_id = None

    # ── Build inputs ─────────────────────────────────────────────────
    if tmpl.io_category == "channel_to_channel":
        inputs_json = f'[{{"Channels":[{{"v":1,"id":"{current_channel_id}"}}]}}]'
        new_channel_id = f"{op_id}.0.0"
        outputs_json = (
            f'[{{"Channels":[{{"v":1,"id":"{new_channel_id}",'
            f'"p":"{current_channel_id}","n":"{channel_name}","a":true}}]}}]'
        )

    elif tmpl.io_category == "channel_to_object":
        # Some segmenters have a second empty channel slot (e.g., Cellpose)
        inputs_json = f'[{{"Channels":[{{"v":1,"id":"{current_channel_id}"}}]}}]'
        # Check if template has second input slot
        try:
            template_inputs = json.loads(tmpl.inputs_raw)
            if len(template_inputs) > 1:
                inputs_json = (
                    f'[{{"Channels":[{{"v":1,"id":"{current_channel_id}"}}]}},'
                    f'{{"Channels":[]}}]'
                )
        except (json.JSONDecodeError, TypeError):
            pass

        new_object_id = f"{op_id}.0.0"
        outputs_json = (
            f'[{{"ObjectTags":[{{"v":1,"id":"{new_object_id}",'
            f'"p":null,"n":"{tmpl.display_name}","a":true,"cm":2,"c":"Cyan"}}]}}]'
        )

    elif tmpl.io_category == "object_to_object":
        # Special case: Compartments needs two ObjectTag inputs (parent + child).
        # Wire the last two produced object IDs; fall back to empty slots if fewer.
        if tmpl.type_id == "arivis.analysis.volume.Compartmentalization":
            obj_ids = all_object_ids or []
            parent_id = obj_ids[-2] if len(obj_ids) >= 2 else (obj_ids[-1] if obj_ids else None)
            child_id  = obj_ids[-1] if obj_ids else None
            parent_ref = f'{{"v":1,"id":"{parent_id}"}}' if parent_id else "null"
            child_ref  = f'{{"v":1,"id":"{child_id}"}}' if child_id else "null"
            inputs_json = f'[{{"ObjectTags":[{parent_ref},{child_ref}]}}]'
        else:
            inputs_json = tmpl.inputs_raw if tmpl.inputs_raw else '[{"ObjectTags":[]}]'
        outputs_json = tmpl.outputs_raw if tmpl.outputs_raw else "[{}]"

    elif tmpl.io_category == "dual_to_object":
        # Needs both ObjectTags and Channels (e.g., NeuronTracer, RegionGrowing)
        inputs_json = (
            f'[{{"ObjectTags":[]}},{{"Channels":[{{"v":1,"id":"{current_channel_id}"}}]}}]'
        )
        outputs_json = tmpl.outputs_raw if tmpl.outputs_raw else "[{}]"

    elif tmpl.io_category == "dual_to_channel":
        # Needs Channels input, produces Channels output (e.g., ObjectMask)
        inputs_json = f'[{{"Channels":[{{"v":1,"id":"{current_channel_id}"}}]}}]'
        new_channel_id = f"{op_id}.0.0"
        outputs_json = (
            f'[{{"Channels":[{{"v":1,"id":"{new_channel_id}",'
            f'"p":"{current_channel_id}","n":"{channel_name}","a":true}}]}}]'
        )

    else:
        inputs_json = tmpl.inputs_raw or "[{}]"
        outputs_json = tmpl.outputs_raw or "[{}]"

    # ── Build settings ────────────────────────────────────────────────
    # Prefer curated generic defaults over user-specific values from template files.
    default = _DEFAULT_SETTINGS.get(tmpl.type_id)
    if default is not None:
        settings_json = json.dumps(default, separators=(",", ":"))
    else:
        settings_json = tmpl.settings_raw or "{}"

    # ── Assemble the XML element ─────────────────────────────────────
    name_attr = f' name="{tmpl.display_name}"' if tmpl.display_name else ""
    xml = (
        f'    <operation type-id="{tmpl.type_id}" id="{op_id}"{name_attr}>\n'
        f'      <inputs>{inputs_json}</inputs>\n'
        f'      <outputs>{outputs_json}</outputs>\n'
        f'      <settings>{settings_json}</settings>\n'
        f'    </operation>'
    )

    return xml, new_channel_id, new_object_id


# ── Public API ───────────────────────────────────────────────────────────

def generate_pipeline(
    operator_names: list[str],
    num_channels: int = 1,
    description: str = "",
) -> tuple[str, list[str]]:
    """Generate a complete .pipeline XML from a list of operator names.

    Args:
        operator_names: Ordered list of operator display names, e.g.,
            ["Denoising", "Blob Finder", "Object Feature Filter"]
        num_channels: Number of image channels in the selection node.
        description: Optional pipeline description attribute.

    Returns:
        (xml_string, list_of_warnings)
        Warnings include unresolved operator names or wiring issues.
    """
    warnings: list[str] = []

    # Resolve all operators first, so we can fail fast
    resolved: list[OperatorTemplate] = []
    for name in operator_names:
        tmpl = resolve_operator(name)
        if tmpl is None:
            warnings.append(f"Unknown operator: '{name}' — skipped")
        else:
            resolved.append(tmpl)

    if not resolved:
        return "", ["No valid operators found. Cannot generate pipeline."]

    # ── Enforce logical execution order ──────────────────────────────
    # Regardless of the order the LLM recommended them, operators must
    # always follow:  preprocessing → segmentation → object-manipulation → export
    # This prevents e.g. Denoising appearing after Blob Finder when the LLM
    # mentioned it as an afterthought at the end of its recommendation.
    _CATEGORY_ORDER = {
        "channel_to_channel": 0,   # preprocessing
        "channel_to_object":  1,   # segmenters
        "dual_to_object":     1,   # segmenters with channel+object input
        "dual_to_channel":    1,
        "object_to_object":   2,   # object filters / Compartments / Tracking
        "object_to_none":     3,   # exporters
    }
    resolved.sort(key=lambda t: _CATEGORY_ORDER.get(t.io_category, 2))

    # ── Track state ──────────────────────────────────────────────────
    current_channel_id = "arivis.analysis.selection1.0.0"
    channel_name = "Channel #1"
    produced_objects = False  # whether any segmenter has run
    first_segmenter_name: str | None = None
    all_object_ids: list[str] = []  # every object-tag ID produced, in order
    operator_xmls: list[str] = []

    # Instance counters per type-id to ensure unique ids
    instance_counts: dict[str, int] = {}

    for tmpl in resolved:
        # Get instance number
        count = instance_counts.get(tmpl.type_id, 0) + 1
        instance_counts[tmpl.type_id] = count

        xml, new_ch_id, new_obj_id = _build_operator_xml(
            tmpl,
            instance_num=count,
            current_channel_id=current_channel_id,
            channel_name=channel_name,
            all_object_ids=all_object_ids,
        )

        operator_xmls.append(xml)

        # Update pipeline state
        if new_ch_id:
            current_channel_id = new_ch_id
        if new_obj_id:
            produced_objects = True
            all_object_ids.append(new_obj_id)
            if first_segmenter_name is None:
                first_segmenter_name = tmpl.display_name

    # ── Assemble full pipeline ───────────────────────────────────────
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    desc_attr = f' description="{description}"' if description else ""

    parts = [
        "<!--Created by arivis Pro 4.4.0-->",
        f'<pipeline created="{now}" modified="{now}" version="4.4" read_version="4.2"{desc_attr}>',
        "  <operations>",
        _make_selection_node(num_channels),
    ]

    parts.extend(operator_xmls)

    # Add appropriate terminal nodes
    if produced_objects:
        tags_to_delete = [first_segmenter_name] if first_segmenter_name else None
        parts.append(_make_store_objects_node(tags_to_delete))
    else:
        # Preprocessing-only pipeline
        parts.append(_make_voxelresult_node(current_channel_id, channel_name))

    parts.append(_make_end_node())
    parts.append("  </operations>")

    # Layout section
    parts.append("  <layout>")
    parts.append('    <entry name="_viewpartstates">')
    parts.append("    </entry>")
    if produced_objects:
        parts.append('    <entry name="arivis.analysis.store.StoreObjects1">[]</entry>')
    else:
        parts.append("")
    parts.append("  </layout>")

    # Features section
    parts.append('  <features><![CDATA[{"Version":"3.1","Features":[]}]]></features>')
    parts.append("</pipeline>")

    xml_str = "\n".join(parts)

    return xml_str, warnings


def generate_and_save(
    operator_names: list[str],
    filename: str = "",
    num_channels: int = 1,
    description: str = "",
) -> tuple[str, str, list[str]]:
    """Generate and save a pipeline file.

    Args:
        operator_names: Ordered list of operator display names.
        filename: Output filename (auto-generated if empty).
        num_channels: Number of image channels.
        description: Optional pipeline description.

    Returns:
        (saved_path, xml_string, warnings)
    """
    xml_str, warnings = generate_pipeline(
        operator_names,
        num_channels=num_channels,
        description=description,
    )

    if not xml_str:
        return "", "", warnings

    # Auto-generate filename from operators
    if not filename:
        words = "_".join(
            re.sub(r"[^\w]", "", name.replace(" ", "_"))
            for name in operator_names[:4]
        )
        filename = words or "Pipeline"

    safe_name = re.sub(r'[<>:"/\\|?*]', "_", filename)
    if not safe_name.endswith(".pipeline"):
        safe_name += ".pipeline"

    path = OUTPUT_DIR / safe_name
    counter = 1
    while path.exists():
        path = OUTPUT_DIR / f"{Path(safe_name).stem}_{counter}.pipeline"
        counter += 1

    path.write_text(xml_str, encoding="utf-8")
    return str(path), xml_str, warnings


def list_available_operators() -> list[dict]:
    """List all available operators with their display names and categories.

    Useful for providing the LLM with the valid operator set.
    """
    templates = get_templates()
    seen = set()
    operators = []
    for key, tmpl in templates.items():
        if tmpl.type_id in seen:
            continue
        seen.add(tmpl.type_id)
        operators.append({
            "display_name": tmpl.display_name,
            "type_id": tmpl.type_id,
            "io_category": tmpl.io_category,
        })
    return sorted(operators, key=lambda x: x["display_name"])


# ── CLI for testing ──────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    print("Available operators:")
    print("-" * 60)
    for op in list_available_operators():
        print(f"  {op['display_name']:40s} [{op['io_category']}]")
    print()

    # Example: generate a simple pipeline
    test_operators = ["Denoising", "Blob Finder", "Object Feature Filter"]
    print(f"Generating pipeline: {test_operators}")
    print("=" * 60)

    path, xml, warnings = generate_and_save(
        test_operators,
        description="Denoise, detect blobs, filter by features",
    )

    if warnings:
        print(f"Warnings: {warnings}")
    if path:
        print(f"Saved to: {path}")
        print(xml)
