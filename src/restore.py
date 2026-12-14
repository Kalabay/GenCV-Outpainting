import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

from common import orient, weights
from seam import repair7

folder = weights / "round7"


class Block(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.b = nn.Sequential(
            nn.Conv2d(n, n, 3, padding=1), nn.LeakyReLU(0.15), nn.Conv2d(n, n, 3, padding=1)
        )

    def forward(self, x):
        return x + self.b(x) * 0.3


class SR(nn.Module):
    def __init__(self, n=48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(6, n, 3, padding=1),
            *[Block(n) for _ in range(7)],
            nn.Conv2d(n, n, 3, padding=1),
            nn.LeakyReLU(0.15),
            nn.Conv2d(n, 12, 3, padding=1),
            nn.PixelShuffle(2),
        )

    def forward(self, x):
        base = F.interpolate(x, scale_factor=2, mode="bicubic", align_corners=False)
        high = x - F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
        corr = self.net(torch.cat([x - 0.5, high * 6], 1))
        return (base + corr * 0.12).clamp(0, 1)


def model_sr():
    net = SR()
    net.load_state_dict(load_file(str(folder / "sr.safetensors")))
    return net.eval().cuda()


@torch.no_grad()
def up(net, im):
    v = torch.from_numpy(im.copy()).cuda().float().permute(2, 0, 1)[None] / 255.0
    u = net(F.pad(v, (12, 12, 12, 12), mode="reflect"))[0, :, 24:-24, 24:-24]
    return u.permute(1, 2, 0).mul(255).round().byte().cpu().numpy()


def blur(x, s):
    return cv2.GaussianBlur(x, (0, 0), s)


def tonal(out, k):
    src = out[:, k : k + min(k, 36)]

    g = np.abs(src - blur(src, 1.3)).mean(axis=(1, 2))
    dev = src.std(axis=1).mean(1)
    rough = (g + 0.14 * dev)[:, None]
    smooth = cv2.GaussianBlur(rough, (1, 0), sigmaX=0, sigmaY=6)
    weight = (1 - np.clip((smooth - 0.16) / 0.43, 0, 1))[:, :, None]
    flat = src[:, :3].mean(axis=1, keepdims=True)
    wt = weight * np.clip(1 - np.abs(flat - out[:, :k]).mean(2, keepdims=True) / 15, 0, 1)
    return out[:, :k] * (1 - wt) + wt * flat


def finish(img, axis, k, power=0.18, flat=True):
    v = orient(img, axis).astype("float32")
    if k < 6:
        return img
    for a in (v, v[:, ::-1]):
        block = a[:, :k]
        src = a[:, k : k + min(k, 36)]
        energy = np.mean(np.abs(src - blur(src, 1.25)), (1, 2))[:, None]
        energy = cv2.GaussianBlur(energy, (1, 0), sigmaX=0, sigmaY=13)
        fine = block - blur(block, 1.2)
        f = blur(abs(fine).mean(2), 9)
        gate = np.clip((np.maximum(f, energy) - 0.55) / 1.3, 0, 1)
        gain = power * gate * np.clip((energy + 0.6) / (f + 0.6), 0.55, 1.8)
        gain = gain * np.minimum(np.arange(k)[::-1] / 8, 1)[None]
        block += gain[:, :, None] * np.clip(fine, -26, 26)
        if flat:
            block[:] = tonal(a, k)
    return orient(v, axis).round().clip(0, 255).astype("uint8")


def restore(sr, edge, im, axis, k, amount=1.0, smooth=True):
    if k < 16:
        return im
    x = orient(im, axis)
    h, w = x.shape[:2]
    factor = min(640 / max(w, h), math.sqrt(225280 / (h * w)))
    W, H = max(64, 8 * round(w * factor / 8)), max(64, 8 * round(h * factor / 8))

    reduced = cv2.resize(im, (W, H) if not axis else (H, W), interpolation=cv2.INTER_CUBIC)
    pred = up(sr, reduced)
    y = cv2.resize(orient(pred, axis), (w, h), interpolation=cv2.INTER_CUBIC).astype("float32")
    result = x.astype("float32")
    for s, a in [(y, result), (y[:, ::-1], result[:, ::-1])]:
        z = s[:, :k]
        src = a[:, :k]
        diff = z - src
        detail = diff - blur(diff, 2.4)
        weight = np.minimum(np.arange(k)[::-1] / 10.0, 1)[None, :, None]
        src += weight * detail * amount
    out = orient(result, axis).round().clip(0, 255).astype("uint8")
    if smooth:
        out = finish(out, axis, k, 0)
    if edge:
        out = repair7(edge, out, axis, k)
    return out
