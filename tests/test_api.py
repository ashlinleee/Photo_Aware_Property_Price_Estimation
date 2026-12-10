import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import config as C
from app.api import app
from app.cv_features import descriptor, load_image, photo_scores, similarity

pytestmark = pytest.mark.skipif(not (C.ART_DIR / "results.json").exists(), reason="run `python -m app.train` first")
client = TestClient(app)
SAMPLE = next((C.IMG_DIR / "test" / "interior").glob("*.jpg"))


def test_health():
    assert client.get("/api/health").json()["status"] == "ok"


def test_results_schema():
    r = client.get("/api/results").json()
    assert {"cv", "tabular", "meta"} <= r.keys()
    assert len(r["tabular"]["scaling"]) == 16
    assert 0 <= r["cv"]["best"]["test_acc"] <= 1


def test_photo_scores_range():
    s = photo_scores(load_image(SAMPLE))
    assert 0 <= s["brightness"] <= 1 and 0 <= s["clutter"] <= 1 and 0 <= s["edge_density"] <= 1


def test_self_similarity_is_max():
    d = descriptor(load_image(SAMPLE))
    db = __import__("numpy").stack([d, d * 0 + 1 / len(d)])
    assert similarity(d, db, "cosine")[0] >= similarity(d, db, "cosine")[1]


def test_analyze_photo():
    r = client.post("/api/analyze-photo", files={"file": ("x.jpg", SAMPLE.read_bytes(), "image/jpeg")})
    assert r.status_code == 200 and r.json()["label"] in ("interior", "exterior")


def test_predict_with_and_without_photo():
    feats = json.dumps({"Gr Liv Area": 1500, "Overall Qual": 6, "Neighborhood": "NAmes"})
    a = client.post("/api/predict", data={"features": feats}).json()
    assert 50_000 < a["price_tabular"] < 400_000
    b = client.post("/api/predict", data={"features": feats},
                    files={"interior": ("x.jpg", SAMPLE.read_bytes(), "image/jpeg")}).json()
    assert b["photos"][0]["view"] == "int"


def test_bad_inputs():
    assert client.post("/api/predict", data={"features": "nope"}).status_code == 400
    assert client.post("/api/analyze-photo", files={"file": ("x.jpg", b"garbage", "image/jpeg")}).status_code == 400


def test_out_of_domain_photo_rejected():
    import cv2, numpy as np
    noise = np.random.default_rng(0).integers(0, 255, (300, 300, 3), dtype=np.uint8)
    data = cv2.imencode(".jpg", noise)[1].tobytes()
    a = client.post("/api/analyze-photo", files={"file": ("n.jpg", data, "image/jpeg")}).json()
    assert a["accepted"] is False and a["reasons"]
    r = client.post("/api/predict", data={"features": "{}"}, files={"exterior": ("n.jpg", data, "image/jpeg")})
    assert r.status_code == 422


def test_wrong_slot_used_with_warning():
    """The user's slot choice wins: a photo the classifier thinks is an interior is still used as the exterior,
    with a warning (the classifier is ~85% accurate on real web photos, so it must not block the user)."""
    r = client.post("/api/predict", data={"features": "{}"},
                    files={"exterior": ("x.jpg", SAMPLE.read_bytes(), "image/jpeg")})
    assert r.status_code == 200
    p = r.json()["photos"][0]
    assert p["view"] == "ext" and any("used as the exterior" in w for w in p["warnings"])


@pytest.mark.parametrize("name", ["ext_cottage.jpg", "ext_indian_house.jpg"])
def test_real_world_exteriors_accepted(name):
    """Real web exterior photos must be accepted in the exterior slot and change the photo-aware estimate."""
    data = (C.DATA_DIR / "web_photos" / "exterior" / name).read_bytes()
    a = client.post("/api/analyze-photo", files={"file": (name, data, "image/jpeg")}).json()
    assert a["accepted"]
    r = client.post("/api/predict", data={"features": "{}"}, files={"exterior": (name, data, "image/jpeg")})
    assert r.status_code == 200 and r.json()["photo_effect"] != 0


@pytest.mark.parametrize("name", ["olx_bathroom.jpg", "olx_bedroom.jpg"])
def test_real_world_interiors_accepted(name):
    """Indian OLX listing photos (outside the US training set) must still be recognised as interiors."""
    data = (Path(__file__).parent / "fixtures" / name).read_bytes()
    a = client.post("/api/analyze-photo", files={"file": (name, data, "image/jpeg")}).json()
    assert a["accepted"] and a["label"] == "interior"
    r = client.post("/api/predict", data={"features": "{}"}, files={"interior": (name, data, "image/jpeg")})
    assert r.status_code == 200, r.text


def test_text_screenshot_rejected():
    import cv2, numpy as np
    img = np.full((256, 256, 3), 255, np.uint8)
    for i in range(11):
        cv2.putText(img, "lorem ipsum", (5, 20 + i * 22), 0, 0.6, (0, 0, 0), 1)
    a = client.post("/api/analyze-photo", files={"file": ("t.jpg", cv2.imencode(".jpg", img)[1].tobytes(), "image/jpeg")}).json()
    assert not a["accepted"]
