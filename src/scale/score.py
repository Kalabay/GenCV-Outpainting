from pathlib import Path
import sys, time, csv, math, datetime, os
from concurrent.futures import ThreadPoolExecutor

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from common import read, orient, rgb, data
from evaluate import models, predict, pixel_scores
from seam import loadedge
import fusion as f
import numpy as np
import lpips, torch

folder = data / "size"
dest = root / "results/size"
stop = datetime.datetime.fromisoformat(os.environ.get("STOP_SIZE", "2099-01-01T00:00:00"))
methods = ["fal", "original", "small", "all"]
cases = read(root / "scale/test.json")


def load(r):
    path = folder / r["id"]
    return [rgb(path / (name + ".png")) for name in ["ref", "flux", "original", "small", "all"]]


def tensor(z):
    return (
        torch.as_tensor(np.ascontiguousarray(z), device="cuda").permute(0, 3, 1, 2).float() / 127.5
        - 1
    )


@torch.inference_mode()
def run():
    start = time.monotonic()
    torch.set_num_threads(3)
    trained = root / "training/fixed"
    mixers = models(
        trained
        if all((trained / n / "done.json").exists() for n in ("strict", "multiB"))
        else root / "checkpoints/fixed"
    )
    edge = loadedge()
    alex = lpips.LPIPS(net="alex", verbose=False).cuda().eval()
    dest.mkdir(parents=True, exist_ok=True)
    file = dest / "final.csv"
    fields = [
        "sha",
        "source",
        "pct",
        "method",
        "lpips",
        "mae",
        "psnr",
        "ssim",
        "seam",
        "detail_error",
        "center_error",
    ]
    done = set()
    if file.exists():
        with file.open() as src:
            done = {(r["sha"], r["method"]) for r in csv.DictReader(src)}
    work = [r for r in cases if any((r["sha"], m) not in done for m in methods)]
    if not work:
        return
    with file.open("a", newline="") as out, ThreadPoolExecutor(5) as pool:
        writer = csv.DictWriter(out, fieldnames=fields)
        if not done:
            writer.writeheader()
        pending = []

        def drain():
            future, row = pending.pop(0)
            row.update(future.result())
            assert all(math.isfinite(row[k]) for k in fields[4:])
            writer.writerow(row)
            out.flush()

        fetch = pool.submit(load, work[0])
        for i, r in enumerate(work):
            if datetime.datetime.now() >= stop:
                raise TimeoutError("Time limit")
            ref, u, *others = fetch.result()
            if i + 1 < len(work):
                fetch = pool.submit(load, work[i + 1])
            a, k = r["axis"], r["k"]
            x = ref.copy()
            v = orient(x, a)
            v[:, :k] = 0
            v[:, -k:] = 0
            y = u.copy()
            orient(y, a)[:, k:-k] = v[:, k:-k]
            images = [y]
            for z in others:
                images.append(predict(mixers, edge, x, u, z, a, k)[0])
            bands = f.sides(ref, a, k)
            preds = [f.sides(y, a, k) for y in images]
            target = tensor(bands).repeat(len(images), 1, 1, 1)
            per = (
                alex(tensor(np.concatenate(preds, 0)), target)
                .reshape(len(images), 2)
                .mean(1)
                .cpu()
                .tolist()
            )
            for name, y, p, score in zip(methods, images, preds, per):
                if (r["sha"], name) in done:
                    continue
                delta = np.abs(orient(y, a)[:, k:-k].astype(np.int16) - v[:, k:-k]).max()
                assert delta == 0
                row = dict(
                    sha=r["sha"],
                    source=r["source"],
                    pct=r["pct"],
                    method=name,
                    lpips=score,
                    seam=float(np.abs(f.gradient(y, a, k) - f.gradient(ref, a, k)).mean()),
                    detail_error=float(
                        abs(np.log((f.hf(y, a, k) + 0.1) / (f.hf(ref, a, k) + 0.1)))
                    ),
                    center_error=int(delta),
                )
                path = dest / "outputs" / r["id"] / (name + ".png")
                pending.append((pool.submit(pixel_scores, p, bands, path, y), row))
            while len(pending) > 8:
                drain()
            if i == 0 or (i + 1) % 25 == 0 or i + 1 == len(work):
                print("score", i + 1, len(work), round(time.monotonic() - start, 1), flush=True)
        while pending:
            drain()


if __name__ == "__main__":
    run()
