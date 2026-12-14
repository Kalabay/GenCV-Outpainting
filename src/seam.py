import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

from common import weights

folder = weights / "round7"


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(width, width, 3, padding=1), nn.SiLU(), nn.Conv1d(width, width, 3, padding=1)
        )

    def forward(self, x):
        return x + self.net(x)


class Seam7(nn.Module):
    def __init__(self, width=80):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(33, width, 5, padding=2),
            nn.SiLU(),
            *[Block(width) for i in range(5)],
            nn.Conv1d(width, 16, 1),
        )

    def forward(self, x):
        center = x[:, 16:17]
        local = F.avg_pool1d(center, 7, 1, 3, count_include_pad=False)
        z = x - local
        scale = 3 + F.avg_pool1d(
            z[:, 12:22].abs().mean(1, keepdim=True), 9, 1, 4, count_include_pad=False
        )
        inp = torch.cat([z / scale, scale.log() * 0.25], 1)
        return center + self.layers(inp) * scale


def loadedge():
    net = Seam7()
    net.load_state_dict(load_file(str(folder / "seam.safetensors")))
    return net.cuda().eval()


def asbatch(x):
    return torch.as_tensor(x, device="cuda").permute(0, 3, 2, 1).reshape(-1, 32, x.shape[1]).float()


@torch.no_grad()
def repair7(net, x, axis, k):
    if k < 16:
        return x
    v = x.swapaxes(0, 1).copy() if axis else x.copy()
    if v.shape[1] - 2 * k < 16:
        return x
    a = asbatch(np.stack([s[:, k - 16 : k + 16] for s in (v, v[:, ::-1])]))
    y = net(F.pad(a, (16, 16), mode="replicate"))[:, :, 16:-16]
    t = torch.linspace(0, 1, 16, device="cuda").pow(3)[None, :, None]
    p = torch.lerp(a[:, :16], y, t).clamp(0, 255).round().byte()
    p = p.reshape(2, 3, 16, -1).permute(0, 3, 2, 1).cpu().numpy()
    for i, s in enumerate((v, v[:, ::-1])):
        s[:, k - 16 : k] = p[i]
    return v.swapaxes(0, 1) if axis else v
