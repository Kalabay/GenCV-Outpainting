from pathlib import Path
import csv, sys, time, datetime, os
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from lama import network
import torch
import torch.nn.functional as F
import lpips
from safetensors.torch import save_file

folder = root / "data/size"
dest = root / "results/size"
dest.mkdir(exist_ok=True, parents=True)
plan = list(csv.DictReader((root / "scale/plan.csv").open()))
pool = np.load(folder / "pool.npy", mmap_mode="r")
torch.set_num_threads(3)
torch.manual_seed(2026)
torch.backends.cudnn.allow_tf32 = True
torch.backends.cuda.matmul.allow_tf32 = True
deadline = datetime.datetime.fromisoformat(os.environ.get("STOP_SIZE", "2099-01-01T00:00:00"))


def checktime():
    if datetime.datetime.now() >= deadline:
        raise TimeoutError("Time limit")


def load(idx):
    x = torch.from_numpy(pool[idx]).cuda().permute(0, 3, 1, 2).float() / 255
    return x.contiguous()


def mask_for(idx, k):
    axes = torch.as_tensor([int(plan[i]["axis"]) for i in idx], device="cuda").view(-1, 1, 1, 1)
    w = torch.arange(256, device="cuda")
    v = ((w < k) | (w >= 256 - k)).float().view(1, 1, 1, -1)
    return torch.where(axes.bool(), v.transpose(-2, -1), v).contiguous()


def bands(img, idx, k):
    axes = torch.as_tensor([int(plan[i]["axis"]) for i in idx], device="cuda").view(-1, 1, 1, 1)
    z = torch.where(axes.bool(), img.transpose(-2, -1), img)
    return torch.cat([z[:, :, :, :k], z[:, :, :, -k:]], 0)


def contrast(z):
    low = F.avg_pool2d(z, 5, stride=1, padding=2, count_include_pad=False)
    return F.avg_pool2d((z - low).abs(), 16, stride=16)


def indices(split):
    return [i for i, r in enumerate(plan) if r["split"] == split]


def compare(net, alex, split):
    result = []
    with torch.no_grad():
        for k in (32, 51):
            vals = indices(split)
            for i in range(0, len(vals), 8):
                idx = vals[i : i + 8]
                x = load(idx)
                mask = mask_for(idx, k)
                y = net(x * (1 - mask), mask)
                y = (y.clamp(0, 1) * 255).round() / 255
                y = y * mask + x * (1 - mask)
                assert ((y - x) * (1 - mask)).abs().max() == 0
                a, b = bands(y, idx, k), bands(x, idx, k)
                per = alex(2 * a - 1, 2 * b - 1).view(2, -1).mean(0)
                mae = (a - b).abs().mean((1, 2, 3)).view(2, -1).mean(0) * 255
                psnr = -10 * torch.log10(
                    (a - b).square().mean((1, 2, 3)).view(2, -1).mean(0).clamp(min=1e-12)
                )
                scores = torch.stack([per, mae, psnr], 1).cpu().numpy()
                assert np.isfinite(scores).all()
                for j, values in zip(idx, scores):
                    result.append(
                        [plan[j]["sha"], plan[j]["source"], 25 if k == 32 else 40, *values]
                    )
    return result


def write(name, items):
    with (dest / name).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sha", "source", "pct", "lpips", "mae", "psnr"])
        writer.writerows(items)


def fit(name, feat, alex):
    train = indices("train")
    choices = [i for i in train if name == "all" or int(plan[i]["small"])]
    rng = np.random.default_rng(20261214)
    draws = []
    while len(draws) < len(train):
        draws.extend(rng.permutation(choices).tolist())
    draws = draws[: len(train)]
    assert set(draws) == set(choices)
    net = network()
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1.5e-5, weight_decay=0.01)
    rng = np.random.default_rng(2026)
    seen = set()
    t = time.monotonic()
    with (dest / (name + "_training.csv")).open("w", newline="") as log:
        writer = csv.writer(log)
        writer.writerow(["step", "seconds", "seen", "loss", "mae", "lpips", "grad"])
        for i in range(0, len(draws), 8):
            checktime()
            idx = draws[i : i + 8]
            x = load(idx)
            if rng.random() < 0.5:
                x = x.flip(-1)
            k = int(rng.choice([32, 51]))
            mask = mask_for(idx, k)
            opt.zero_grad(set_to_none=True)
            out = net(x * (1 - mask), mask)
            a, b = bands(out, idx, k), bands(x, idx, k)
            mae = (a - b).abs().mean()
            perc = feat(2 * a - 1, 2 * b - 1).mean()
            tex = (contrast(a) - contrast(b)).abs().mean()
            loss = mae + 0.7 * perc + 1.5 * tex
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
            opt.step()
            seen.update(idx)
            step = i // 8 + 1
            row = [
                step,
                round(time.monotonic() - t, 2),
                len(seen),
                loss.item(),
                mae.item(),
                perc.item(),
                grad.item(),
            ]
            writer.writerow(row)
            if step in [1, 10] or step % 50 == 0 or i + 8 >= len(draws):
                log.flush()
                print(name, *row[:4], flush=True)
            if step in (80, 560):
                print(
                    name,
                    "dev",
                    step,
                    np.mean([r[3] for r in compare(net, alex, "dev")]),
                    flush=True,
                )
    assert seen == set(choices)
    save_file(
        {k: p.detach().contiguous() for k, p in net.named_parameters() if p.requires_grad},
        str(dest / (name + ".safetensors")),
    )
    (dest / (name + "_seen.txt")).write_text("\n".join(plan[j]["sha"] for j in sorted(seen)) + "\n")
    write(name + "_dev.csv", compare(net, alex, "dev"))


if __name__ == "__main__":
    feat = lpips.LPIPS(net="squeeze", verbose=False).cuda().eval().requires_grad_(False)
    alex = lpips.LPIPS(net="alex", verbose=False).cuda().eval().requires_grad_(False)
    for name in ["all", "small"]:
        if not (dest / (name + "_dev.csv")).exists():
            fit(name, feat, alex)
            torch.cuda.empty_cache()
    for name, path in [
        ("all", dest / "all.safetensors"),
        ("small", dest / "small.safetensors"),
        ("base", None),
    ]:
        checktime()
        net = network(path)
        res = compare(net, alex, "test")
        write(name + "_test.csv", res)
        print(name, "test", len(res), np.mean([r[3] for r in res]), flush=True)
        del net
