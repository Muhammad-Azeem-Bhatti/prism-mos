import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_ROOT = os.environ.get(
    "PRISM_DATA_ROOT", r"D:\BrainTumorClassificationByFeatureSubsetSelection"
)
FIGSHARE_MAT_DIR = os.environ.get(
    "PRISM_FIGSHARE_DIR", os.path.join(DATA_ROOT, "figshare_dataset_complete")
)
RAW_FEATURES_CSV = os.environ.get(
    "PRISM_RAW_FEATURES",
    os.path.join(DATA_ROOT, "figshare_brain_tumor_hybrid_features.csv"),
)
BRATS_FEATURES_CSV = os.environ.get(
    "PRISM_BRATS_CSV",
    os.path.join(DATA_ROOT, "BRATS COMPARISON", "BraTS_Combined_2420.csv"),
)
EXTERNAL_ROOT = os.environ.get(
    "PRISM_EXTERNAL_ROOT",
    r"D:\FEATURE SUBSET SELECTION UPDATED\External Validation",
)
BRISC_MANIFEST = os.environ.get(
    "PRISM_BRISC_MANIFEST",
    os.path.join(EXTERNAL_ROOT, "brisc_manifest_with_overlap_flag.csv"),
)
MANUSCRIPT_DIR = os.environ.get(
    "PRISM_MANUSCRIPT_DIR", r"d:\AI PROJECTS\RESEARCHPAPER1\MDPI Format"
)
