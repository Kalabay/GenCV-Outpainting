from collections import Counter
import csv, math, json, statistics, sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
planpath = root / "scale"
dest = root / "results/size"


def rows(file):
    with file.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write(file, table):
    if file.parent == planpath / "metrics":
        file = dest / "check" / file.name
        file.parent.mkdir(exist_ok=True, parents=True)
    with file.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=table[0].keys())
        w.writeheader()
        w.writerows(table)


def mean(table, k):
    return statistics.mean(float(r[k]) for r in table)


def check(path):
    plan = rows(planpath / "plan.csv")
    assert len(plan) == len({r["sha"] for r in plan}) == 9370
    sets = {s: {r["sha"] for r in plan if r["split"] == s} for s in ["dev", "test", "train"]}
    assert [len(v) for v in sets.values()] == [48, 320, 9002]
    control = {r["sha"] for r in plan if int(r["small"])}
    assert control < sets["train"] and len(control) == 640
    counts = Counter((r["source"], r["pct"]) for r in plan if r["split"] == "test")
    assert set(counts.values()) == {32} and len(counts) == 10
    assert sum(bool(r["previous"]) for r in plan if r["split"] == "test") == 130
    old = json.loads((root / "experiment/mix.json").read_text("utf-8-sig"))
    assert not {r.get(k, "") for r in old for k in ("id", "sha")} & sets["test"]
    assert len({r["source"] for r in plan}) == 5
    items = json.loads((planpath / "test.json").read_text("utf-8-sig"))
    assert {r["sha"] for r in items} == sets["test"]
    for name, pool in [("small", control), ("all", sets["train"])]:
        seen = set((path / (name + "_seen.txt")).read_text().splitlines())
        assert seen == pool
        log = rows(path / (name + "_training.csv"))
        assert len(log) == 1126 and int(log[-1]["seen"]) == len(pool)
        assert all(math.isfinite(float(r["loss"])) for r in log)
    return {r["sha"]: r for r in plan if r["split"] == "test"}


def summary(path, stage):
    manifest = path
    if stage == "final" and not (path / "all_seen.txt").exists():
        manifest = planpath / "metrics"
    cases = check(manifest)
    if stage == "component":
        methods = ["base", "small", "all"]
        fields = ["lpips", "mae", "psnr"]
        table = []
        for m in methods:
            for r in rows(path / (m + "_test.csv")):
                table.append(dict(r, method=m))
    else:
        methods = ["fal", "original", "small", "all"]
        fields = ["lpips", "mae", "psnr", "ssim", "seam", "detail_error"]
        table = rows(path / "final.csv")
        assert all(float(r["center_error"]) == 0 for r in table)
    lookup = {(r["sha"], r["pct"], r["method"]): r for r in table}
    assert (
        len(lookup) == len(table) == len(cases) * len(methods) * (2 if stage == "component" else 1)
    )
    for r in table:
        assert cases[r["sha"]]["source"] == r["source"]
        assert all(math.isfinite(float(r[f])) for f in fields)
    by_source = ["Total"] + sorted({r["source"] for r in cases.values()})
    by_source += ["previous130", "new190"]
    out = []
    pairs = []
    for group in by_source:
        for pct in ["both", "25", "40"]:
            keys = []
            for key, case in cases.items():
                if group in ("previous130", "new190"):
                    if bool(case["previous"]) != (group == "previous130"):
                        continue
                elif group != "Total" and case["source"] != group:
                    continue
                widths = ["25", "40"] if stage == "component" else [case["pct"]]
                for w in widths:
                    if pct == "both" or w == pct:
                        keys.append((key, w))
            assert len(keys) > 0
            stats = {}
            for m in methods:
                values = [lookup[h, w, m] for h, w in keys]
                stats[m] = {f: mean(values, f) for f in fields}
                out.append(dict(source=group, pct=pct, method=m, n=len(keys), **stats[m]))
            for ref in methods[:-1]:
                a = stats[ref]["lpips"]
                b = stats["all"]["lpips"]
                count = sum(
                    float(lookup[h, w, "all"]["lpips"]) < float(lookup[h, w, ref]["lpips"])
                    for h, w in keys
                )
                pairs.append(
                    dict(
                        source=group,
                        pct=pct,
                        baseline=ref,
                        n=len(keys),
                        wins=count,
                        ties=sum(
                            float(lookup[h, w, "all"]["lpips"]) == float(lookup[h, w, ref]["lpips"])
                            for h, w in keys
                        ),
                        delta=b - a,
                        gain_pct=100 * (a - b) / a,
                    )
                )
                if path == dest and group == "Total" and pct == "both" and ref == "small":
                    print(
                        stage,
                        group,
                        len(keys),
                        round(a, 6),
                        round(b, 6),
                        count,
                        round(100 * (a - b) / a, 3),
                    )
    assert sum(r["n"] for r in out if r["pct"] == "both" and r["source"] == "Total") == len(table)
    write(path / (stage + "_summary.csv"), out)
    write(path / (stage + "_pairs.csv"), pairs)


if __name__ == "__main__":
    folder = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else dest
    if (folder / "base_test.csv").exists() or folder == planpath / "metrics":
        summary(folder, "component")
    if folder == planpath / "metrics":
        assert (folder / "final.csv").exists()
        from controls import validate

        validate(folder)
        assert len(rows(dest / "check/controls.csv")) == 3
    if (folder / "final.csv").exists():
        summary(folder, "final")
