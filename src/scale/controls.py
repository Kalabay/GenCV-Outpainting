from collections import Counter
import random
from summary import rows, write, dest, planpath, mean


def sample(seed):
    plan = rows(planpath / "plan.csv")
    n = Counter(r["source"] for r in plan if int(r["small"]))
    chosen = set()
    rng = random.Random(seed)
    for src in sorted(n):
        group = sorted(r["sha"] for r in plan if r["split"] == "train" and r["source"] == src)
        chosen.update(rng.sample(group, n[src]))
    assert len(chosen) == 640
    for r in plan:
        r["small"] = int(r["sha"] in chosen)
    return plan, chosen


def validate(data):
    allrows = []
    known = set()
    for seed, sub in [(None, ""), (9387, "9387"), (9388, "9388")]:
        file = data / sub / "small_test.csv"
        if not file.exists():
            continue
        if seed:
            _, ids = sample(seed)
        else:
            ids = {r["sha"] for r in rows(planpath / "plan.csv") if int(r["small"])}
        assert ids == set((data / sub / "small_seen.txt").read_text().splitlines())
        assert len(rows(data / sub / "small_training.csv")) == 1126
        assert frozenset(ids) not in known
        known.add(frozenset(ids))
        metrics = rows(file)
        assert len(metrics) == 640
        assert {(r["sha"], r["pct"]) for r in metrics} == {
            (r["sha"], r["pct"]) for r in rows(data / "all_test.csv")
        }
        allrows.append(
            dict(
                seed=seed or 9386,
                lpips=mean(metrics, "lpips"),
                mae=mean(metrics, "mae"),
                psnr=mean(metrics, "psnr"),
            )
        )
    write(data / "controls.csv", allrows)


def run():
    import train_size as t
    from train_size import lpips, torch

    feat = lpips.LPIPS(net="squeeze", verbose=False).cuda().eval().requires_grad_(False)
    alex = lpips.LPIPS(net="alex", verbose=False).cuda().eval().requires_grad_(False)
    for seed in (9387, 9388):
        t.checktime()
        t.dest = dest / str(seed)
        t.dest.mkdir(exist_ok=True, parents=True)
        if (t.dest / "small_test.csv").exists():
            continue
        print("subset", seed, flush=True)
        t.plan, _ = sample(seed)
        torch.manual_seed(2026)
        if not (t.dest / "small_dev.csv").exists():
            t.fit("small", feat, alex)
        net = t.network(t.dest / "small.safetensors")
        res = t.compare(net, alex, "test")
        t.write("small_test.csv", res)
        del net
        validate(dest)


if __name__ == "__main__":
    run()
