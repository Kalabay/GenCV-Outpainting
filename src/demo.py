import sys
import subprocess
from pathlib import Path
from datetime import datetime
import numpy as np
from common import rgb, put, home, layout, orient


def branch(name, folder, axis, k, seq, version):
    x = rgb(folder / "input.png")
    if name == "lama":
        import lama

        y = lama.predict(lama.load(), x, axis, k)
    elif name == "fal":
        import flux

        net = flux.load(1.1)
        if seq:
            y = flux.two(net, x, axis, k, 2026)
        else:
            y = flux.generate(net, x, axis, k, k, 2026, long=1024)
    else:
        import boost

        (first, old, sd), sr, edge, prev = boost.load()
        if version != "original":
            old = boost.network(home / "results/size" / (version + ".safetensors"))
        y = boost.predict(((first, old, sd), sr, edge, prev), x, axis, k, seq)
    put(folder / (name + ".png"), y)


def demo(image, ratio, version, seq):
    folder = home / "results" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    original = rgb(Path(image))
    frame, a, k, left, top, pad, strip = layout(original, ratio)
    result = frame.copy()
    if k >= 12:
        x = pad(frame)
        view = orient(x, a)
        view[:, :k] = 0
        view[:, -k:] = 0
        put(folder / "input.png", x)
        methods = [version] if version in ("lama", "fal") else ["fal", "boost"]
        for name in methods:
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "branch",
                    name,
                    str(folder),
                    str(a),
                    str(k),
                    seq,
                    version,
                ],
                check=True,
            )
        y = rgb(folder / (methods[0] + ".png"))
        if len(methods) == 2:
            from evaluate import models, predict
            from seam import loadedge

            trained = home / "training/fixed"
            if not all((trained / m / "done.json").exists() for m in ("strict", "multiB")):
                trained = home / "checkpoints/fixed"
            y = predict(models(trained), loadedge(), x, y, rgb(folder / "boost.png"), a, k)[0]
        orient(y, a)[:, k:-k] = view[:, k:-k]
        result = strip(y)
    h, w = original.shape[:2]
    assert np.array_equal(result[top : top + h, left : left + w], original)
    put(folder / "result.png", result)
    print(folder / "result.png")


if __name__ == "__main__":
    if sys.argv[1] == "branch":
        _, _, method, folder, axis, k, seq, version = sys.argv
        branch(method, Path(folder), int(axis), int(k), bool(int(seq)), version)
    else:
        demo(*sys.argv[1:])
