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


def classifier_features(bgr, n: int = 3) -> np.ndarray:
    """Scene layout features for the interior/exterior classifier (more robust to new photo sources than raw
    colour histograms): per cell of an n×n grid, hue vector × saturation, saturation, brightness mean/std, edge
    density, blue-sky, white and vegetation shares; gradient-orientation histograms of the top and bottom halves; LBP."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hue, s, v = hsv[..., 0] * np.pi / 90, hsv[..., 1] / 255, hsv[..., 2] / 255
    mag, ang = cv2.cartToPolar(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1), angleInDegrees=True)
    edges = cv2.Canny(gray, 80, 160) > 0
    sky = (hsv[..., 0] > 90) & (hsv[..., 0] < 130) & (hsv[..., 1] > 10) & (hsv[..., 2] > 120)  # blue sky, incl. pale haze
    white = (hsv[..., 1] <= 10) & (hsv[..., 2] > 200)  # overcast sky, white walls or ceilings
    veg = (hsv[..., 0] > 30) & (hsv[..., 0] < 90) & (hsv[..., 1] > 60) & (hsv[..., 2] > 40)
    out = []
    for i in range(n):
        for j in range(n):
            c = (slice(i * SIZE // n, (i + 1) * SIZE // n), slice(j * SIZE // n, (j + 1) * SIZE // n))
            out += [np.cos(hue[c]).mean() * s[c].mean(), np.sin(hue[c]).mean() * s[c].mean(), s[c].mean(), v[c].mean(),
                    v[c].std(), edges[c].mean(), sky[c].mean(), white[c].mean(), veg[c].mean()]
    # Sky that touches the top edge of the frame (open sky) vs sky seen through windows: connected components of
    # sky-or-white pixels that reach row 0
    skyish = ((sky | white) & ~edges).astype(np.uint8)
    _, lab, stats, _ = cv2.connectedComponentsWithStats(skyish, connectivity=4)
    top_ids = np.setdiff1d(np.unique(lab[0][skyish[0] > 0]), [0])
    top_sky = np.isin(lab, top_ids)
    out += [top_sky.mean(), top_sky[: SIZE // 3].mean(), (top_sky & sky).mean(), float(skyish[0].mean())]
    for half in (slice(0, SIZE // 2), slice(SIZE // 2, SIZE)):
        h, _ = np.histogram(ang[half] % 180, bins=9, range=(0, 180), weights=mag[half])
        out += list(h / (h.sum() + 1e-9))
    return np.concatenate([np.array(out, dtype=np.float32), lbp_hist(gray)])


def augment(bgr, rng, n: int = 4) -> list:
    """Original, mirror and n random crop/flip/colour-jitter variants, so the classifier learns layout, not one
    photo source's framing and colour grading."""
    out = [bgr, cv2.flip(bgr, 1)]
    for _ in range(n):
        w = int(SIZE * rng.uniform(0.7, 1.0)); x0, y0 = rng.integers(0, SIZE - w + 1, 2)
        x = cv2.resize(bgr[y0:y0 + w, x0:x0 + w], (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        if rng.random() < 0.5:
            x = cv2.flip(x, 1)
        hsv = cv2.cvtColor(x, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + rng.uniform(-6, 6)) % 180
        hsv[..., 1] *= rng.uniform(0.7, 1.3); hsv[..., 2] *= rng.uniform(0.75, 1.25)
        out.append(cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR))
    return out
