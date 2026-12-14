import json
import os
from pathlib import Path

import cv2
import numpy as np

home = Path(__file__).resolve().parent
weights = home / "weights"
data = home / "data"
os.environ["TORCH_HOME"] = str(weights / "torch")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
cv2.setNumThreads(1)


def read(p):
    return json.loads(Path(p).read_text("utf-8-sig"))


def save(p, obj):
    Path(p).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf8")


def orient(x, a):
    return x.swapaxes(0, 1) if a else x


def rgb(p):
    z = cv2.imread(str(p), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if z is None:
        raise FileNotFoundError(p)
    return z[:, :, ::-1].copy()


def put(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(".tmp.png")
    if not cv2.imwrite(str(t), x[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 2]):
        raise IOError(t)
    t.replace(p)


def target(x, ratio):
    from fractions import Fraction

    w, h = map(int, ratio.split(":"))
    if min(w, h) < 1:
        raise ValueError("Обе стороны должны быть больше нуля")
    f = Fraction(w, h)
    w, h = f.numerator, f.denominator
    H, W = x.shape[:2]
    n = max((W + w - 1) // w, (H + h - 1) // h)
    l, t = (n * w - W) // 2, (n * h - H) // 2
    if n * n * w * h > 30000000:
        raise ValueError("Холст больше 30 Мп")
    return n * w, n * h, l, t


def layout(x, ratio):
    W, H, l, t = target(x, ratio)
    h, w = x.shape[:2]
    a = int(H * w > W * h)
    start, end = (t, H - h - t) if a else (l, W - w - l)
    k = max(start, end)
    frame = np.pad(x, ((t, H - h - t), (l, W - w - l), (0, 0)), mode="edge")

    def pad(y):
        return orient(np.pad(orient(y, a), ((0, 0), (k - start, k - end), (0, 0)), mode="edge"), a)

    def strip(y):
        return orient(orient(y, a)[:, k - start : k - start + (H if a else W)], a)

    assert np.array_equal(strip(pad(frame)), frame)
    return frame, a, k, l, t, pad, strip
