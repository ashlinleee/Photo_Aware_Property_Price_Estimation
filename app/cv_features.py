"""Classical CV: pixels -> colour spaces -> photo scores / descriptor -> similarity -> label."""
import cv2
import numpy as np

SIZE = 256


def load_image(src) -> np.ndarray:
    """Load BGR image from a path or raw bytes, resized to SIZE x SIZE."""
    if isinstance(src, (bytes, bytearray)):
        img = cv2.imdecode(np.frombuffer(src, np.uint8), cv2.IMREAD_COLOR)
    else:
        img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image")
    return cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def colour_spaces(bgr):
    return {
        "rgb": cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
        "hsv": cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV),
        "gray": cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY),
    }


def photo_scores(bgr) -> dict:
    sp = colour_spaces(bgr)
    hsv, gray = sp["hsv"], sp["gray"]
    # brightness: mean V channel (HSV separates luminance from chroma)
    brightness = float(hsv[..., 2].mean() / 255.0)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 80, 160) > 0
    edge_density = float(edges.mean())
    # clutter: share of 16x16 blocks with busy edges (spatially spread detail)
    blocks = edges.reshape(16, 16, 16, 16).mean(axis=(1, 3))
    clutter = float((blocks > 0.08).mean())
    # colourfulness (Hasler & Suesstrunk 2003)
    r, g, b = [c.astype(float) for c in cv2.split(sp["rgb"])]
    rg, yb = r - g, 0.5 * (r + g) - b
    colorfulness = float((np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean())) / 100.0)
    sharpness = float(np.log1p(cv2.Laplacian(gray, cv2.CV_64F).var()))
    return dict(brightness=brightness, edge_density=edge_density, clutter=clutter,
                colorfulness=colorfulness, sharpness=sharpness)


def _texture(gray):
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    hog, _ = np.histogram(ang % 180, bins=9, range=(0, 180), weights=mag)
    grid = mag.reshape(4, 64, 4, 64).mean(axis=(1, 3)).ravel()  # 4x4 spatial layout
    return np.concatenate([hog / (hog.sum() + 1e-9), grid / (grid.sum() + 1e-9)])


def descriptor(bgr, space: str = "hsv", texture: bool = True) -> np.ndarray:
    sp = colour_spaces(bgr)
    if space == "hsv":
        h = cv2.calcHist([sp["hsv"]], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256])
    elif space == "rgb":
        h = cv2.calcHist([sp["rgb"]], [0, 1, 2], None, [8, 4, 4], [0, 256] * 3)
    elif space == "gray":
        h = cv2.calcHist([sp["gray"]], [0], None, [128], [0, 256])
    else:
        raise ValueError(space)
    h = h.ravel()
    h = h / (h.sum() + 1e-9)
    return np.concatenate([h, _texture(sp["gray"])]) if texture else h


def similarity(q: np.ndarray, db: np.ndarray, metric: str = "cosine") -> np.ndarray:
    """Higher = more similar."""
    if metric == "cosine":
        return db @ q / (np.linalg.norm(db, axis=1) * np.linalg.norm(q) + 1e-9)
    if metric == "chi2":
        return -0.5 * (((db - q) ** 2) / (db + q + 1e-9)).sum(axis=1)
    if metric == "euclidean":
        return -np.linalg.norm(db - q, axis=1)
    if metric == "intersection":
        return np.minimum(db, q).sum(axis=1)
    raise ValueError(metric)


def knn_label(q, db, labels, metric="cosine", k=5):
    s = similarity(q, db, metric)
    idx = np.argsort(-s)[:k]
    votes = {}
    for i in idx:
        votes[labels[i]] = votes.get(labels[i], 0) + 1
    label = max(votes, key=votes.get)
    return label, votes[label] / k, idx, s[idx]


def scene_cues(bgr) -> np.ndarray:
    """Interior/exterior cues: sky-like pixels in the top third, vegetation overall and in the lower third."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = (hsv[..., i].astype(float) for i in range(3))
    sky = ((h > 90) & (h < 130) & (s > 40) & (v > 120)) | ((s < 30) & (v > 200))
    veg = (h > 30) & (h < 90) & (s > 60) & (v > 40)
    return np.array([sky[: SIZE // 3].mean(), veg.mean(), veg[2 * SIZE // 3:].mean()])


def classifier_features(bgr) -> np.ndarray:
    """Descriptor + photo scores + scene cues, input to the interior/exterior classifier."""
    return np.concatenate([descriptor(bgr, "hsv", True), list(photo_scores(bgr).values()), scene_cues(bgr)])
