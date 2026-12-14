import hashlib

import numpy as np
import torch
from safetensors.torch import load_file

from common import orient, weights

here = weights / "baselines"


def load():
    p = here / "big-lama.pt"
    assert (
        hashlib.sha256(p.read_bytes()).hexdigest()
        == "344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9"
    )
    return torch.jit.load(str(p), map_location="cuda").eval()


@torch.no_grad()
def fill(model, im, m):
    x = torch.tensor(im.copy(), device="cuda").permute(2, 0, 1)[None].float() / 255
    mask = torch.tensor(m.copy(), device="cuda")[None, None].float()
    out = model(x * (1 - mask), mask)
    assert torch.isfinite(out).all()
    result = out[0].permute(1, 2, 0).mul(255).clamp(0, 255).round().byte().cpu().numpy()
    result[m == 0] = im[m == 0]
    return result


def network(path=None):
    net = load()
    for k, p in net.named_parameters():
        p.requires_grad_(int(k.split(".")[2]) >= 18)
    if path:
        state = load_file(str(path))
        assert set(state) == {k for k, p in net.named_parameters() if p.requires_grad}
        net.load_state_dict(state, strict=False)
    return net.eval()


def predict(net, x, axis, k):
    mask = np.ones(x.shape[:2], dtype="uint8")
    orient(mask, axis)[:, k:-k] = 0
    h, w = mask.shape
    pad = [(0, -h % 8), (0, -w % 8)]
    frame = np.pad(x, pad + [(0, 0)], mode="symmetric")
    result = fill(net, frame, np.pad(mask, pad, mode="symmetric"))
    return result[:h, :w]
