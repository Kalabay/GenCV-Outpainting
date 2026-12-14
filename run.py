from pathlib import Path
import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
import tempfile
from collections import Counter
from statistics import mean

root = Path(__file__).resolve().parent
src = root / "src"
run_dir = src / "results/size"
archives = root.parent / "GenCV_Files"


def execute(file, *args):
    subprocess.run([sys.executable, "-u", file, *args], cwd=src, check=True)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check():
    execute("scale/summary.py", "scale/metrics")
    plan = rows(src / "scale/plan.csv")
    credits = rows(src / "scale/openimages.csv")
    external = rows(src / "sources/external_images.csv")
    assert {r["oid"] for r in plan if r["oid"]} == {r["id"] for r in credits}
    assert {r["sha"] for r in plan if not r["oid"]} == {r["sha256"] for r in external}
    initial = rows(src / "experiment/results.csv")
    for method in ["lama", "promax", "fal", "poisson", "wave", "guard"]:
        values = [float(r["lpips"]) for r in initial if r["method"] == method]
        assert len(values) == 390
        print("390", method, round(mean(values), 5))
    votes = rows(root / "votes.csv")
    cases = json.loads((src / "scale/test.json").read_text())
    scores = rows(src / "scale/metrics/final.csv")
    lookup = {(r["sha"][:16], r["method"]): float(r["lpips"]) for r in scores}
    assert [int(r["n"]) for r in votes] == list(range(1, 321))
    assert {r["id"] for r in votes} == {r["id"] for r in cases}
    groups = Counter((r["source"], r["pct"], r["left"]) for r in votes)
    assert len(groups) == 20 and set(groups.values()) == {16}
    meta = {r["id"]: r for r in cases}
    for v in votes:
        for name in ["source", "pct", "axis"]:
            assert v[name] == str(meta[v["id"]][name])
        a = v["left"]
        b = {"all": "fal", "fal": "all"}[a]
        assert v["winner"] == {"L": a, "R": b, "T": "tie"}[v["vote"]]
        for m in [a, b]:
            assert float(v["lpips_" + m]) == lookup[v["id"], m]
    for m in ["fal", "original", "small", "all"]:
        print(m, "LPIPS", round(mean(lookup[r["id"], m] for r in votes), 5))
    print("LPIPS wins", sum(float(v["lpips_all"]) < float(v["lpips_fal"]) for v in votes))
    print("Astra    all   fal   tie")
    for group in sorted({v["source"] for v in votes}) + ["Total"]:
        result = Counter(v["winner"] for v in votes if group == "Total" or v["source"] == group)
        print(group, result["all"], result["fal"], result["tie"])
    mix = json.loads((src / "experiment/mix.json").read_text(encoding="utf8"))
    fit = {r["key"] for r in mix if r["split"] == "fit"}
    assert len(fit) == 640
    for name in ("strict", "multiB"):
        seen = src / "checkpoints/fixed" / name / "seen.json"
        assert set(json.loads(seen.read_text())) == fit
    for r in rows(run_dir / "check/final_summary.csv"):
        if r["source"] == "new190" and r["pct"] == "both":
            print("new190", r["method"], round(float(r["lpips"]), 5))


def extract(names):
    for name in names:
        filename = name + ".zip"
        file = archives / filename
        if not file.exists():
            file = root / filename
        expected = next(r for r in rows(root / "files.csv") if r["file"] == filename)
        with file.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected["sha256"]:
                raise ValueError(filename)
        print("Extracting", filename, flush=True)
        with zipfile.ZipFile(file) as pack:
            for item in pack.infolist():
                p = (src / item.filename).resolve()
                if not p.is_relative_to(src):
                    raise ValueError(item.filename)
                if p.is_file():
                    with p.open("rb") as f, pack.open(item) as g:
                        if (
                            hashlib.file_digest(f, "sha256").digest()
                            != hashlib.file_digest(g, "sha256").digest()
                        ):
                            raise FileExistsError(p)
                else:
                    pack.extract(item, src)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action",
        choices=[
            "check",
            "unpack",
            "mix",
            "fit",
            "controls",
            "generate",
            "score",
            "all",
            "demo",
            "cards",
            "pdf",
        ],
        nargs="?",
        default="check",
    )
    parser.add_argument("files", nargs="*")
    parser.add_argument("--ratio", default="16:9")
    parser.add_argument(
        "--version", choices=["small", "all", "original", "fal", "lama"], default="all"
    )
    parser.add_argument("--seq", action="store_true")
    args = parser.parse_args()
    action = args.action
    if action == "check":
        check()
    elif action == "unpack":
        if not args.files or set(args.files) - {"data", "cache", "trained", "models", "mix", "fusion"}:
            parser.error("unpack data [cache] [trained] [models] [mix] [fusion]")
        extract(args.files)
    elif action == "pdf":
        with tempfile.TemporaryDirectory(dir=root) as work:
            subprocess.run(
                ["tectonic", "--outdir", work, "main.tex"], cwd=root / "paper", check=True
            )
            shutil.copyfile(Path(work) / "main.pdf", root / "README.pdf")
    elif action == "demo":
        if len(args.files) != 1:
            parser.error("demo photo.jpg --ratio 16:9")
        execute(
            "demo.py",
            str(Path(args.files[0]).resolve()),
            args.ratio,
            args.version,
            str(int(args.seq)),
        )
    elif action == "cards":
        execute("scale/cards.py", str(run_dir / "cards"))
    elif action == "mix":
        if (run_dir / "final.csv").exists():
            parser.error("Обучите сети смешивания до расчёта метрик в чистой копии.")
        for name in ["strict", "multiB"]:
            execute("train.py", name)
    elif action == "controls":
        execute("scale/controls.py")
    else:
        if action in ("fit", "all"):
            if (src / "data/size").is_dir() and any((src / "data/size").glob("*/all.png")):
                parser.error(
                    "Для нового обучения распакуйте data и models в чистую копию без cache."
                )
            if (run_dir / "all.safetensors").exists() and not (run_dir / "all_dev.csv").exists():
                parser.error("Для обучения нужна копия без trained.")
            execute("scale/train_size.py")
        if action in ("generate", "all"):
            execute("scale/generate.py", "flux")
            execute("scale/generate.py", "boost")
        if action in ("score", "all"):
            execute("scale/score.py")
            execute("scale/summary.py")


if __name__ == "__main__":
    main()
