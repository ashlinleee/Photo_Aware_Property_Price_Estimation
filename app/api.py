"""FastAPI service: results dashboard data, photo analysis and price estimation."""
import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import config as C
from .cv_features import classifier_features, descriptor, knn_label, load_image, photo_scores, similarity
from .train import add_interactions

app = FastAPI(title="Photo-Aware Property Price Estimation", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
MAX_UPLOAD = 8 * 1024 * 1024
MIN_AGREEMENT = 0.6  # below this the view prediction is reported as uncertain


@lru_cache
def results():
    p = C.ART_DIR / "results.json"
    if not p.exists():
        raise HTTPException(503, "Artifacts missing - run `python -m app.train` first")
    return json.loads(p.read_text())


def _mlflow_models():
    import mlflow
    import mlflow.sklearn
    mlflow.set_tracking_uri(C.MLFLOW_URI)
    out = {}
    for k in ("base", "photo"):
        uri = f"models:/{C.MLFLOW_MODEL}-{k}@champion"
        cols = [c["name"] for c in mlflow.models.get_model_info(uri).signature.inputs.to_dict()]
        out[k] = {"model": mlflow.sklearn.load_model(uri), "columns": cols, "photo": k == "photo"}
    return out


@lru_cache
def models():
    try:
        if C.MODEL_SOURCE == "mlflow":
            return _mlflow_models()
        return {k: joblib.load(C.ART_DIR / f"model_{k}.joblib") for k in ("base", "photo")}
    except Exception as e:
        raise HTTPException(500, f"Could not load models ({type(e).__name__}: {e}). "
                                 "Re-train with `python -m app.train` in this environment.")


@lru_cache
def cv_index():
    z = np.load(C.ART_DIR / "cv_index.npz")
    db, metric = z["db"], results()["cv"]["config"]["metric"]
    top1 = [np.max(similarity(db[i], np.delete(db, i, 0), metric)) for i in range(len(db))]
    # Threshold = weakest best-match any index photo has to the rest of the index
    clf = joblib.load(C.ART_DIR / "cv_classifier.joblib")
    return db, list(z["labels"]), list(z["paths"]), float(np.min(top1)), clf


async def read_upload(f: UploadFile) -> bytes:
    data = await f.read()
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "Image too large (max 8 MB)")
    return data


def analyse(data: bytes, k: int = 5):
    try:
        bgr = load_image(data)
    except ValueError:
        raise HTTPException(400, "Unsupported or corrupt image")
    cfg = results()["cv"]["config"]
    db, labels, paths, thr, clf = cv_index()
    _, _, idx, sims = knn_label(descriptor(bgr, cfg["space"], cfg["texture"]), db, labels, cfg["metric"], k)
    proba = clf.predict_proba([classifier_features(bgr)])[0]
    label, conf = str(clf.classes_[proba.argmax()]), float(proba.max())
    scores = photo_scores(bgr)
    # Hard rejections: only images that are clearly not photographs. Thresholds come from real web listing photos
    # (dataset/web_photos: contrast >= 0.13, sharpness 4.8-7.5, LBP entropy >= 0.75) versus noise, text and blanks.
    reasons, warnings = [], []
    if scores["contrast"] < 0.03 or scores["sharpness"] < 2.5:
        reasons.append("image is almost uniform (blank or extremely blurred)")
    if scores["sharpness"] > 9.0:
        reasons.append(f"image looks like pixel noise (sharpness {scores['sharpness']:.2f} > 9.0)")
    if scores["lbp_entropy"] < 0.6:
        reasons.append(f"image looks like text or graphics, not a photo (texture entropy {scores['lbp_entropy']:.2f} < 0.60)")
    # Soft checks: reported, but the photo is still used
    if sims[0] < thr:
        warnings.append(f"looks different from the training photos (best match {sims[0]:.3f} < {thr:.3f}); scores are less certain")
    if conf < MIN_AGREEMENT:
        warnings.append(f"classifier is unsure of the view ({conf:.0%})")
    return dict(label=label, confidence=conf, accepted=not reasons, reasons=reasons, warnings=warnings, threshold=thr,
                scores=scores,
                neighbours=[dict(path=paths[i], label=labels[i], similarity=float(s)) for i, s in zip(idx, sims)],
                config=cfg)


@app.get("/api/health")
def health():
    return {"status": "ok", "artifacts": (C.ART_DIR / "results.json").exists()}


@app.get("/api/results")
def get_results():
    return results()


@app.get("/api/meta")
def meta():
    return results()["meta"]


@app.post("/api/analyze-photo")
async def analyze_photo(file: UploadFile = File(...)):
    return analyse(await read_upload(file))


@app.post("/api/predict")
async def predict(features: str = Form(...), exterior: UploadFile | None = File(None),
                  interior: UploadFile | None = File(None)):
    try:
        user = json.loads(features)
    except json.JSONDecodeError:
        raise HTTPException(400, "features must be JSON")
    m = results()["meta"]
    row = {c: float(user.get(c, m["defaults"][c])) for c in C.NUM_FEATURES}
    nb = user.get("Neighborhood", m["neighborhoods"][0])
    if nb not in m["neighborhoods"]:
        raise HTTPException(400, f"Unknown neighbourhood {nb}")
    photos, used = dict(m["photo_defaults"]), []
    for pre, f in (("ext", exterior), ("int", interior)):
        if f is not None and f.filename:
            a = analyse(await read_upload(f))
            view = "exterior" if pre == "ext" else "interior"
            if not a["accepted"]:
                raise HTTPException(422, f"{view.title()} photo rejected: " + "; ".join(a["reasons"]))
            if a["label"] != view:  # the user's slot choice wins; the classifier only warns
                a["warnings"].append(f"classifier thinks this looks like an {a['label']} ({a['confidence']:.0%}); "
                                     f"used as the {view} photo as you chose")
            used.append(dict(view=pre, **a))
            for s in C.PHOTO_SCORES:
                photos[f"{pre}_{s}"] = a["scores"][s]
    out = {}
    for name, bundle, ph in [(k, b, photos) for k, b in models().items()] + [("photo_none", models()["photo"], m["photo_defaults"])]:
        X = pd.DataFrame([{**row, **(ph if bundle["photo"] else {})}])
        X = add_interactions(X)
        for n in m["neighborhoods"]:
            X[f"nb_{n}"] = 1.0 if n == nb else 0.0
        try:
            out[name] = float(np.expm1(bundle["model"].predict(X[bundle["columns"]])[0]))
        except Exception as e:  # typically a scikit-learn version mismatch with the saved model
            raise HTTPException(500, f"Model prediction failed ({type(e).__name__}: {e}). "
                                     "Re-train with `python -m app.train` in this environment.")
    return dict(price_tabular=out["base"], price_with_photo=out["photo"],
                photo_delta=out["photo"] - out["base"], price_photo_no_upload=out["photo_none"],
                photo_effect=out["photo"] - out["photo_none"], photos=used, inputs={**row, "Neighborhood": nb})


@app.get("/images/{rel:path}")
def image(rel: str):
    p = C.image_path(rel).resolve()
    if C.ROOT not in p.parents or p.suffix.lower() != ".jpg" or not p.is_file():
        raise HTTPException(404, "Image not found")
    return FileResponse(p)
if C.FRONTEND_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=C.FRONTEND_DIR), name="static")


@app.get("/")
def index():
    return FileResponse(C.FRONTEND_DIR / "index.html")
