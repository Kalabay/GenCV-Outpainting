from pathlib import Path
import math, sys, os, time, datetime
import numpy as np
import cv2

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from common import rgb, put, read, data, orient
import torch

folder = data / "size"
dest = root / "results/size"
cases = read(root / "scale/test.json")
stop = datetime.datetime.fromisoformat(os.environ.get("STOP_SIZE", "2099-01-01T00:00:00"))


def get(r):
    path = folder / r["id"]
    x = rgb(path / "ref.png")
    a, k = r["axis"], r["k"]
    v = orient(x, a)
    v[:, :k] = 0
    v[:, -k:] = 0
    return path, x, a, k


def flux_jobs(todo):
    import flux

    state = flux.load(1.1)
    for r in todo:
        path, x, a, k = get(r)
        y = flux.generate(state, x, a, k, k, r["seed"], long=1024)
        assert y.shape == x.shape
        put(path / "flux.png", y)
        yield r


def boost_jobs(todo):
    import boost as b

    (first, old, sd), sr, edge, prev = b.load()
    versions = {
        "original": old,
        "small": b.network(dest / "small.safetensors"),
        "all": b.network(dest / "all.safetensors"),
    }
    for r in todo:
        path, x, a, k = get(r)
        v = orient(x, a)
        h, w = v.shape[:2]
        scale = min(640 / max(w, h), math.sqrt(225280 / (w * h)))
        mw, mh = max(8, 8 * round(w * scale / 8)), max(8, 8 * round(h * scale / 8))
        gap = max(8, 8 * round(k * mw / w / 8))
        assert mw - 2 * gap >= 96 and mh >= 128
        frame = np.zeros((mh, mw, 3), np.uint8)
        frame[:, gap:-gap] = cv2.resize(
            v[:, k:-k], (mw - 2 * gap, mh), interpolation=cv2.INTER_AREA
        )
        mask = np.ones((mh, mw), np.uint8)
        mask[:, gap:-gap] = 0
        frame, mask = orient(frame, a), orient(mask, a)
        draft = b.fill(first, frame, mask)
        extra = b.clean(sd, draft, mask, 2026)
        for name, net in versions.items():
            raw = b.fill(net, frame, mask)
            z = orient(b.enrich(raw, extra, mask, a, gap), a)
            y = v.copy()
            y[:, :k] = cv2.resize(z[:, :gap], (k, h), interpolation=cv2.INTER_CUBIC)
            y[:, -k:] = cv2.resize(z[:, -gap:], (k, h), interpolation=cv2.INTER_CUBIC)
            y = b.finalize(prev, orient(y, a).copy(), a, k)
            y = b.finish(b.restore(sr, edge, y, a, k), a, k, 0.18)
            assert np.array_equal(orient(y, a)[:, k:-k], v[:, k:-k])
            put(path / (name + ".png"), y)
        yield r


if __name__ == "__main__":
    torch.set_num_threads(3)
    branch = sys.argv[1]
    t = time.monotonic()
    files = ["flux"] if branch == "flux" else ["original", "small", "all"]
    todo = [
        r for r in cases if not all((folder / r["id"] / (name + ".png")).exists() for name in files)
    ]
    if not todo:
        sys.exit()
    jobs = flux_jobs if branch == "flux" else boost_jobs
    for i, _ in enumerate(jobs(todo), 1):
        if i == 1 or i % 25 == 0 or i == len(todo):
            print(branch, i, len(todo), round(time.monotonic() - t, 1), flush=True)
        if datetime.datetime.now() >= stop:
            raise TimeoutError("Time limit")
