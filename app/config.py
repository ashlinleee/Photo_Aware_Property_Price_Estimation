from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "dataset"
# Accept the original layout (dataset/...) or a flat upload (CSV, valid/, test/, and train's exterior/ +
# interior/ at the repo root, as produced by GitHub's web uploader).
CSV_PATH = next((p for p in (DATA_DIR / "AmesHousing.csv", ROOT / "AmesHousing.csv") if p.exists()),
                DATA_DIR / "AmesHousing.csv")
IMG_DIR = next((p for p in (DATA_DIR / "Property listing photos.v2i.folder", ROOT) if (p / "valid").is_dir()),
               DATA_DIR / "Property listing photos.v2i.folder")


def split_dir(split: str) -> Path:
    d = IMG_DIR / split
    return IMG_DIR if split == "train" and not d.is_dir() and (IMG_DIR / "exterior").is_dir() else d


def image_path(rel: str) -> Path:
    """'train/exterior/x.jpg' -> real file path under either layout."""
    split, rest = rel.split("/", 1)
    return split_dir(split) / rest
ART_DIR = ROOT / "artifacts"
FRONTEND_DIR = ROOT / "frontend"
SEED = 42

# MLflow: local SQLite store by default; set MLFLOW_TRACKING_URI to use a server (e.g. http://localhost:5000)
import os  # noqa: E402
MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")
MLFLOW_MODEL = "photo-aware-price"
# API model source: "local" (artifacts/*.joblib, default) or "mlflow" (registry alias @champion)
MODEL_SOURCE = os.environ.get("MODEL_SOURCE", "local")

# Form-level tabular features (kept small so the web form stays usable)
NUM_FEATURES = [
    "Gr Liv Area", "Overall Qual", "Overall Cond", "Year Built", "Year Remod/Add",
    "Total Bsmt SF", "1st Flr SF", "Garage Cars", "Garage Area", "Full Bath",
    "TotRms AbvGrd", "Fireplaces", "Lot Area", "Kitchen Qual", "Exter Qual",
]
CAT_FEATURES = ["Neighborhood"]
QUAL_MAP = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1}
PHOTO_SCORES = ["brightness", "edge_density", "clutter", "colorfulness", "sharpness", "contrast", "lbp_entropy"]
PHOTO_FEATURES = [f"{v}_{s}" for v in ("ext", "int") for s in PHOTO_SCORES]
