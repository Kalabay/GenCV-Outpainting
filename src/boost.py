import math

import cv2
import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn

from common import orient, weights
from lama import fill, network
from restore import finish, model_sr, restore
from seam import loadedge
from stable import clean, scene

here = weights / "round5"


def gauss(x, sigma):
    y = cv2.GaussianBlur(x, (0, 0), sigma)
    if x.ndim == 3 and y.ndim == 2:
        return y[:, :, None]
    return y


def detail(x):
    return x - gauss(x, 1.25)


def enrich(draft, extra, m, axis, k):
    def orient(x):
        return x.swapaxes(0, 1) if axis else x

    a = orient(draft).astype("float32")
    b = orient(extra).astype("float32")
    result = a.copy()
    for x, y, z in [(a, b, result), (a[:, ::-1], b[:, ::-1], result[:, ::-1])]:
        gr = np.mean(np.abs(detail(x)), axis=2)
        strip = gr[:, k : k + 32]
        energy = cv2.GaussianBlur(strip.mean(1)[:, None], (1, 0), sigmaX=0, sigmaY=14)
        local = gauss(gr, 7)[:, :k]
        weight = np.maximum(energy, local)
        gate = np.clip((weight - 0.8) / 2.5, 0, 1)[:, :, None]
        envelope = np.minimum(np.arange(k)[::-1] / 12.0, 1)[None, :, None]
        diff = y[:, :k] - x[:, :k]
        change = diff - gauss(diff, 10) * 0.45
        val = x[:, :k] + envelope * gate * change
        residual = detail(val)
        actual = gauss(np.abs(residual).mean(2), 10)
        aim = energy * 0.4 + local * 0.6
        gain = np.clip((aim + 0.35) / (actual + 0.35), 1.0, 2.1) - 1
        val += envelope * gate * ((0.25 + gain[:, :, None]) * 0.8 * residual)
        fine = x[:, :k] - gauss(x[:, :k], 0.8)
        val += envelope * gate * 0.42 * fine
        z[:, :k] = val
    ans = orient(np.uint8(np.clip(result.round(), 0, 255)))
    ans[m == 0] = draft[m == 0]
    return ans


def repair(y, axis, k):
    src = (y.swapaxes(0, 1) if axis else y).astype("float32")
    for x in (src, src[:, ::-1]):
        gap = x[:, k] - x[:, k - 1]
        local = cv2.GaussianBlur(gap, (1, 0), sigmaX=0, sigmaY=2.2)
        shift = np.clip(0.75 * local, -14, 14)
        t = np.arange(12) / 11
        x[:, k - 12 : k] += shift[:, None, :] * (t**2)[None, :, None]
    return np.uint8(np.clip((src.swapaxes(0, 1) if axis else src).round(), 0, 255))


def edge(x, axis, k):
    z = orient(x, axis)
    b = np.stack([q[:, k - 8 : k + 8] for q in (z, z[:, ::-1])])
    return torch.as_tensor(b, device="cuda").permute(0, 3, 2, 1).float().reshape(6, 16, -1)


class Seam(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(16, 32, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(32, 32, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(32, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(32, 8, 1),
        )
        self.register_buffer("scale", torch.linspace(0.125, 1.0, 8).reshape(1, -1, 1))

    def forward(self, x):
        residual = self.layers((x - x[:, 8:9]) / 32) * self.scale * 32
        return (x[:, :8] + residual).clamp(0, 255)


def boundary():
    net = Seam()
    net.load_state_dict(load_file(here / "boundary.safetensors"))
    return net.cuda().eval()


@torch.no_grad()
def correct(net, x, axis, k):
    if k < 8:
        return x
    z = net(edge(x, axis, k)).reshape(2, 3, 8, -1).permute(0, 3, 2, 1).round().byte().cpu().numpy()
    out = orient(x, axis).copy()
    out[:, k - 8 : k] = z[0]
    out[:, ::-1][:, k - 8 : k] = z[1]
    return orient(out, axis)


def finalize(net, b, axis, k):
    if k < 8:
        return b
    prior = repair(b, axis, k) if k >= 12 else b
    edge = correct(net, b, axis, k)
    z = orient(prior, axis).copy()
    new = orient(edge, axis)
    for x, y in [(z, new), (z[:, ::-1], new[:, ::-1])]:
        t = np.array([0.15, 0.45, 0.85, 1.0])[None, :, None]
        x[:, k - 4 : k] = np.rint(x[:, k - 4 : k] * (1 - t) + y[:, k - 4 : k] * t)
    return orient(z, axis)


def joint(net, x, m, axis, k, seed, method):
    ep2, gan, sd = net
    draft = fill(ep2, x, m)
    a = fill(gan, x, m)
    extra = clean(sd, draft, m, seed)
    return enrich(a, extra, m, axis, k)


def separate(net, x, m, axis, k, seed, method):
    b = orient(x, axis).copy()
    mask = orient(m, axis).copy()

    def side(img, ma, s):
        first = joint(net, orient(img, axis), orient(ma, axis), axis, k, s, method)
        return orient(first, axis)

    y = side(b[:, :-k], mask[:, :-k], seed)
    b[:, :-k] = y
    mask[:, :-k] = 0
    return orient(side(b, mask, seed + 10000), axis)


def render(net, x, m, axis, k, seed, method, seq):
    fn = separate if seq else joint
    result = fn(net, x, m, axis, k, seed, method)
    assert np.array_equal(result[m == 0], x[m == 0])
    return result


def expand(net, image, wide, high, seed, method, seq=False):
    from fractions import Fraction

    factor = Fraction(wide, high)
    w0, h0 = factor.numerator, factor.denominator
    h, w = image.shape[:2]
    n = max(math.ceil(w / w0), math.ceil(h / h0))
    W, H = n * w0, n * h0
    if W == w and H == h:
        return image, 0, 0
    if W * H > 30000000:
        raise ValueError("Requested output too large for demo")
    axis = int(H * w > W * h)
    src = orient(image, axis)
    finalW, finalH = (W, H) if not axis else (H, W)
    sh, sw = src.shape[:2]
    scale = min(640 / max(finalW, finalH), math.sqrt(225280 / (finalW * finalH)))
    mw, mh = max(8, 8 * round(finalW * scale / 8)), max(8, 8 * round(finalH * scale / 8))
    gap = (finalW - sw) // 2
    k = max(8, 8 * round(gap * mw / finalW / 8))
    if mw - 2 * k < 96 or mh < 128:
        raise ValueError("Aspect ratio too extreme for a single pass")
    frame = np.zeros((mh, mw, 3), np.uint8)
    frame[:, k:-k] = cv2.resize(src, (mw - 2 * k, mh), interpolation=cv2.INTER_AREA)
    m = np.ones((mh, mw), np.uint8)
    m[:, k:-k] = 0
    f = orient(frame, axis)
    mask = orient(m, axis)
    p = render(net, f, mask, axis, k, seed, method, seq)
    p = orient(p, axis)
    out = np.empty((finalH, finalW, 3), np.uint8)
    after = finalW - sw - gap
    offset = (finalH - sh) // 2
    if gap:
        out[:, :gap] = cv2.resize(p[:, :k], (gap, finalH), interpolation=cv2.INTER_CUBIC)
    if after:
        out[:, -after:] = cv2.resize(p[:, -k:], (after, finalH), interpolation=cv2.INTER_CUBIC)
    out[:, gap : gap + sw] = np.pad(
        src, ((offset, finalH - sh - offset), (0, 0), (0, 0)), mode="edge"
    )
    out = orient(out, axis)
    y, x = (offset, gap) if not axis else (gap, offset)
    assert np.array_equal(out[y : y + h, x : x + w], image)
    return out, x, y


def load():
    torch.manual_seed(2026)
    torch.set_num_threads(4)
    sr = model_sr()
    net = (
        network(weights / "round3/ep2.safetensors"),
        network(weights / "round6/enlarged/best.safetensors"),
        scene(),
    )
    return net, sr, loadedge(), boundary()


def predict(state, x, axis, k, seq):
    net, sr, edge_net, prev = state
    crop = orient(orient(x, axis)[:, k:-k], axis)
    y, l, t = expand(net, crop, x.shape[1], x.shape[0], 2026, "free", seq)
    y = finalize(prev, y, axis, k)
    return finish(restore(sr, edge_net, y, axis, k), axis, k, 0.18)
