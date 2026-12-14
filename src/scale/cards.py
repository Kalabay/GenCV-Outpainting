from pathlib import Path
import csv, json, random, cv2, numpy as np, collections, sys
from concurrent.futures import ThreadPoolExecutor

root = Path(__file__).resolve().parents[1]
dest = Path(sys.argv[1])
dest.mkdir(exist_ok=True, parents=True)
cv2.setNumThreads(1)
cases = json.loads((root / "scale/test.json").read_text("utf-8-sig"))
rng = random.Random(128902)
groups = collections.defaultdict(list)
for r in cases:
    groups[r["source"], r["pct"]].append(r)
items = []
for key, group in sorted(groups.items()):
    assert len(group) == 32
    rng.shuffle(group)
    for i, r in enumerate(group):
        items.append(
            dict(
                id=r["id"],
                source=r["source"],
                pct=r["pct"],
                axis=r["axis"],
                left="all" if i < 16 else "fal",
            )
        )
rng.shuffle(items)
for n, row in enumerate(items, 1):
    row["n"] = n
with (dest.parent / "key.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=items[0])
    w.writeheader()
    w.writerows(items)


def sheet(k):
    block = items[(k - 1) * 4 : k * 4]
    frames = []
    for r in block:
        parts = []
        for m in ["all", "fal"] if r["left"] == "all" else ["fal", "all"]:
            x = cv2.imread(str(root / "results/size/outputs" / r["id"] / (m + ".png")))
            h, w = x.shape[:2]
            scale = min(610 / w, 505 / h, 1)
            parts.append(
                cv2.resize(x, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
            )
        h, w = parts[0].shape[:2]
        canvas = np.full((h + 35, 1248, 3), 235, np.uint8)
        direction = "top / bottom" if r["axis"] else "left / right"
        caption = str(r["n"]).zfill(3) + "    " + direction + "    " + str(r["pct"]) + "%"
        cv2.putText(
            canvas, caption, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.57, (35, 35, 35), 1, cv2.LINE_AA
        )
        for t, x in enumerate(parts):
            start = t * 624 + (624 - w) // 2
            canvas[29 : h + 29, start : start + w] = x
        frames.append(canvas)
    ok = cv2.imwrite(
        str(dest / ("%02d.png" % k)), np.vstack(frames), [cv2.IMWRITE_PNG_COMPRESSION, 1]
    )
    assert ok


with ThreadPoolExecutor(8) as pool:
    list(pool.map(sheet, range(1, 81)))
