import argparse
import csv
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import data, home, orient, read, rgb, save

import cv2
import lpips
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from fusion import Mix, anchored, as_tensor, bands, bundle, smooth, split


def load_src(row):
    return rgb(data / row["file"])


def inputs(row):
    x = load_src(row)
    v = orient(x, row["axis"])
    k = row["k"]
    v[:, :k] = 0
    v[:, -k:] = 0
    return x


def energy(x):
    y = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    hh, ww = y.shape[-2:]
    y = y[:, :, : hh // 2 * 2, : ww // 2 * 2]
    a, b, c, d = y[:, :, 0::2, 0::2], y[:, :, 0::2, 1::2], y[:, :, 1::2, 0::2], y[:, :, 1::2, 1::2]
    detail = torch.cat([a + b - c - d, a - b + c - d, a - b - c + d], 1) * 0.5
    strength = F.avg_pool2d(detail.abs(), 8, stride=6)
    return torch.log(0.003 + strength)


def wave_error(x, y):
    low = F.avg_pool2d
    return (
        0.6 * (energy(x) - energy(y)).abs().mean()
        + 0.4 * (energy(low(x, 2)) - energy(low(y, 2))).abs().mean()
    )


def prepare(row, mode=None):
    d = data / "cache" / row["key"]
    a, k = row["axis"], row["k"]
    x = inputs(row)
    fn = anchored if mode == "anchor" else bundle
    v = fn(x, rgb(d / "flux.png"), rgb(d / "boost.png"), a, k)
    label = bands(load_src(row), a, k)
    return np.concatenate([v, label], 2)


def unpack(item, k):
    src = (item.shape[2] - 96) // 4
    if src == k:
        return item

    def size(z):
        return cv2.resize(z, (k, z.shape[0]), interpolation=cv2.INTER_LINEAR)

    def row(t):
        return np.concatenate(
            [size(t[:, i * src : (i + 1) * src]) for i in range(3)]
            + [t[:, 3 * src : -src], size(t[:, -src:])],
            axis=1,
        )

    return np.stack([row(z) for z in item])


def prepare_group(row, mode=None):
    x = prepare(row, mode)
    factor = min(1.0, 1024 / max(row["size"]))
    if factor < 1:
        x = np.stack(
            [
                cv2.resize(
                    a, (a.shape[1], round(a.shape[0] * factor)), interpolation=cv2.INTER_AREA
                )
                for a in x
            ]
        )
    k = max(64, 32 * round(row["k"] * factor / 32))
    return k, unpack(x, k)


def samples(groups, used, n=8):
    pool = [k for k, g in groups.items() for _ in g]
    rng = random.Random(8265)
    while True:
        k = rng.choice(pool)
        data = []
        for _ in range(n):
            key, pair = rng.choice(groups[k])
            used.add(key)
            top = rng.randint(0, pair.shape[1] - 224)
            a = pair[rng.randrange(2), top : top + 224]
            if rng.getrandbits(1):
                a = a[::-1]
            data.append(a)
        yield np.stack(data), k


def texture(p):
    z = 0.299 * p[:, 0:1] + 0.587 * p[:, 1:2] + 0.114 * p[:, 2:3]
    hh = (z - smooth(z, 5)).abs()
    return torch.log(0.002 + F.avg_pool2d(hh, 24, 16))


def stability(x, t):
    g = torch.log((x + 0.001).mean((1, 2, 3))) - torch.log((t + 0.001).mean((1, 2, 3)))
    return g.abs().mean()


def trainjob(mode, n, steps, name, style="full", dataset="fixed"):
    dest = Path(name)
    dest.mkdir(exist_ok=True, parents=True)
    if (dest / "done.json").exists():
        return
    assert not (dest / "history.csv").exists()
    save(
        dest / "setup.json",
        dict(mode=mode, n=n, steps=steps, style=style, seed=6924, dataset=dataset),
    )
    t0 = time.monotonic()

    def elapsed():
        return round(time.monotonic() - t0, 1)

    torch.manual_seed(6924)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    rows = read(home / "experiment/mix.json")
    fit = [r for r in rows if r["split"] == "fit"][:n]
    dev = [r for r in rows if r["split"] == "dev"]
    assert len(fit) == n and len(dev) == 48 and not {x["id"] for x in fit} & {x["id"] for x in dev}
    model = Mix(mode).cuda().to(memory_format=torch.channels_last)
    feat = lpips.LPIPS(net="squeeze", verbose=False).eval().cuda().requires_grad_(False)
    checkfeat = lpips.LPIPS(net="alex", verbose=False).eval().cuda().requires_grad_(False)

    def crop(r):
        z = prepare(r, mode)
        top = (z.shape[1] - 320) // 2
        return z[:, top : top + 320], r["k"]

    groups = {}
    with ThreadPoolExecutor(5) as pool:
        valid = [(as_tensor(x), k) for x, k in pool.map(crop, dev)]
        for row, (k, x) in zip(fit, pool.map(lambda r: prepare_group(r, mode), fit)):
            groups.setdefault(k, []).append((row["key"], x))

    @torch.no_grad()
    def check(method):
        model.eval()
        errs = []
        for z, k in valid:
            t = z[:, :, :, :-k]
            label = z[:, :, :, -k:]
            f, b, r, c, o = split(t, k)
            if method == "aligned":
                y = f
            elif method == "boost":
                y = b
            elif method == "blend":
                y = 0.5 * (b + f)
            else:
                y = model(t, k)[0]
            mae = (y - label).abs().mean()
            dist = checkfeat(y * 2 - 1, label * 2 - 1).mean()

            def detail(x):
                z = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
                return (z - smooth(z, 5)).abs().mean((1, 2, 3))

            tex = (torch.log(0.0004 + detail(y)) - torch.log(0.0004 + detail(label))).abs().mean()
            seam = (y[:, :, :, -1] - label[:, :, :, -1]).abs().mean()
            errs.append(torch.stack([dist, mae, tex, seam]))
            if method == "model" and mode in ("tone", "strict"):
                y = model(torch.cat([b, f, r, c, o], 3), k)[0]
                errs.append(
                    torch.stack(
                        [
                            checkfeat(y * 2 - 1, label * 2 - 1).mean(),
                            (y - label).abs().mean(),
                            (torch.log(0.0004 + detail(y)) - torch.log(0.0004 + detail(label)))
                            .abs()
                            .mean(),
                            (y[:, :, :, -1] - label[:, :, :, -1]).abs().mean(),
                        ]
                    )
                )
        model.train()
        vals = torch.stack(errs).mean(0).cpu().numpy()
        return [float(v) for v in vals] + [float(vals @ [1, 0.45, 0.07, 0.25])]

    opt = torch.optim.AdamW(model.parameters(), lr=0.00037, weight_decay=0.005)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1.5e-5)
    used = set()
    batches = samples(groups, used)
    best = 999
    stale = 0
    interval = 150
    with (dest / "history.csv").open("w", newline="") as h:
        w = csv.writer(h)
        w.writerow(["step", "seconds", "lpips", "mae", "detail", "seam", "score", "saved"])
        for m in ["aligned", "boost", "blend"]:
            v = check(m)
            w.writerow([m, elapsed(), *v, 0])
            h.flush()
        for i in range(1, steps + 1):
            bundle8, k = next(batches)
            z = as_tensor(bundle8)
            data = z[:, :, :, :-k]
            label = z[:, :, :, -k:]
            if mode in ("tone", "strict") and (i % 2 == 0):
                data = torch.cat(
                    (data[:, :, :, k : 2 * k], data[:, :, :, :k], data[:, :, :, 2 * k :]), dim=3
                )
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y, g = model(data, k)
            mae = (y - label).abs().mean()
            near = (y[:, :, :, -6:] - label[:, :, :, -6:]).abs().mean()
            p = feat(y * 2 - 1, label * 2 - 1).mean()
            mid = (F.avg_pool2d(y, 24, 16) - F.avg_pool2d(label, 24, 16)).abs().mean()
            tex = (texture(y) - texture(label)).abs().mean()
            loss = 0.76 * p + 0.48 * mae + 0.24 * near + 0.2 * mid
            if style == "full":
                loss = loss + 0.067 * tex
            if style == "wave":
                loss = loss + 0.067 * tex + 0.070 * wave_error(y, label)
            if style == "sharp":
                loss = (
                    0.65 * p
                    + 0.24 * mae
                    + 0.15 * near
                    + 0.15 * mid
                    + 0.13 * tex
                    + 0.034 * (g * (1 - g)).mean()
                )
            if style == "colour":
                loss = 0.35 * p + mae + 0.23 * near + 0.24 * mid + 0.06 * tex
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.35, error_if_nonfinite=True)
            opt.step()
            sched.step()
            if i == 1 or i % interval == 0 or i == steps:
                v = check("model")
                good = v[-1] < best - 0.00015
                if good:
                    best = v[-1]
                    stale = 0
                    beststep = i
                    save(dest / "seen.json", sorted(used))
                    save_file(
                        {k: a.contiguous() for k, a in model.state_dict().items()},
                        str(dest / "snapshot.safetensors"),
                    )
                    (dest / "snapshot.safetensors").replace(dest / "best.safetensors")
                else:
                    stale += 1
                w.writerow([i, elapsed(), *v, int(good)])
                h.flush()
                print(name, i, elapsed(), *[round(x, 5) for x in v], beststep, flush=True)
                if i >= 900 and stale >= 6:
                    break
    save(
        dest / "done.json",
        dict(score=best, step=beststep, stop=i, seconds=elapsed(), seen=len(used)),
    )


if __name__ == "__main__":
    configs = read(home / "configs.json")
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=configs)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--steps", type=int)
    args = parser.parse_args()
    config = configs[args.model]
    folder = args.out or home / "training/fixed" / args.model
    if folder.exists():
        parser.error("Для обучения нужна новая папка")
    trainjob(config["mode"], config["n"], args.steps or config["steps"], folder, config["style"])
