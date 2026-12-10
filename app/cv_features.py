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
    # contrast: RMS contrast of the grayscale image (std / 255)
    contrast = float(gray.std() / 255.0)
    # lbp_entropy: normalised entropy of the uniform-LBP histogram (0 = flat surfaces, 1 = rich texture)
    h = lbp_hist(gray)
    lbp_entropy = float(-(h[h > 0] * np.log2(h[h > 0])).sum() / np.log2(len(h)))
    return dict(brightness=brightness, edge_density=edge_density, clutter=clutter,
                colorfulness=colorfulness, sharpness=sharpness, contrast=contrast, lbp_entropy=lbp_entropy)


_UNIFORM = np.array([bin(i).count("1") if sum(((i >> k) & 1) != ((i >> ((k + 1) % 8)) & 1) for k in range(8)) <= 2
                     else 9 for i in range(256)])  # uniform patterns -> 0..8, non-uniform -> 9


def lbp_hist(gray) -> np.ndarray:
    """8-neighbour, radius-1 rotation-invariant uniform LBP histogram (10 bins, normalised)."""
    g = gray.astype(np.int16)
    c = g[1:-1, 1:-1]
    code = np.zeros_like(c, dtype=np.uint8)
    for k, (dy, dx) in enumerate(((-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1))):
        code |= ((g[1 + dy:g.shape[0] - 1 + dy, 1 + dx:g.shape[1] - 1 + dx] >= c).astype(np.uint8) << k)
    h = np.bincount(_UNIFORM[code].ravel(), minlength=10).astype(float)
    return h / h.sum()


def aggregate_photos(scores: list, how: str = "mean") -> dict:
    """Combine photo-score dicts of several photos of one property into one dict (mean | max | min)."""
    f = {"mean": np.mean, "max": np.max, "min": np.min}[how]
    return {k: float(f([s[k] for s in scores])) for k in scores[0]}


def _texture(gray):
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    hog, _ = np.histogram(ang % 180, bins=9, range=(0, 180), weights=mag)
    grid = mag.reshape(4, 64, 4, 64).mean(axis=(1, 3)).ravel()  # 4x4 spatial layout
    return np.concatenate([hog / (hog.sum() + 1e-9), grid / (grid.sum() + 1e-9), lbp_hist(gray)])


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
