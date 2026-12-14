import cv2
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from scipy.fft import dct, idct
from torch import nn

from common import orient, read, weights
from restore import blur
from seam import repair7

root = weights / "round9"
torch.set_num_threads(4)


def energy(x):
    v = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
    return abs(v - blur(v, 1.25))


def stripblur(x, s):
    return cv2.GaussianBlur(x, (1, 0), sigmaX=0, sigmaY=s)


def color(x, raw, k):
    dist = np.arange(k, 0, -1, dtype=np.float32)[None, :, None]
    y = raw[:, :k].copy()
    overlap = x[:, k : k + 48] - raw[:, k : k + 48]
    near = overlap[:, :6].mean(1, keepdims=True)
    mid = overlap[:, :22].mean(1, keepdims=True)
    wide = overlap.mean(1, keepdims=True)
    base = stripblur(wide.clip(-36, 36), 30)
    coarse = stripblur(mid.clip(-55, 55), 10)
    fine = stripblur(near.clip(-60, 60), 3)
    y += (
        base * np.exp(-dist / 380)
        + (coarse - base) * np.exp(-dist / 100)
        + (fine - coarse) * np.exp(-dist / 24)
    )
    return y


def smoothjoin(x, y, k):
    a = x[:, k : k + 2].mean(1, keepdims=True) - y[:, -2:].mean(1, keepdims=True)
    z = y.copy()
    d = np.arange(k - 1, -1, -1, dtype=np.float32)[None, :, None]
    last = 0.0
    for scale, falloff in [(21, 68), (7, 28), (2.6, 9), (0.9, 3.8)]:
        smooth = stripblur(a, scale)
        z += (smooth - last) * np.exp(-d / falloff)
        last = smooth
    return z


def combine(x, canvas, backup, axis, k, mode):
    a = orient(x, axis).astype("float32")
    b = orient(canvas, axis).astype("float32")
    c = orient(backup, axis).astype("float32")
    result = a.copy()
    for q, r, s, o in [(a, b, c, result), (a[:, ::-1], b[:, ::-1], c[:, ::-1], result[:, ::-1])]:
        z = color(q, r, k)
        src = q[:, k : k + min(k, 56)]
        ref = energy(src)
        shape = stripblur(np.abs(r[:, k : k + min(k, 24)] - src[:, :24]).mean((1, 2))[:, None], 32)
        if mode == "route":
            use = float(ref.mean() > 1.55 and shape.mean() < 25)
            z = z * use + s[:, :k] * (1 - use)
        if mode in ("auto", "dual"):
            generated = energy(r[:, :k]).mean()
            ratio = (generated + 0.15) / (ref.mean() + 0.15)
            green = r[:, :k, 1] - np.maximum(r[:, :k, 0], r[:, :k, 2])

            if (
                ref.mean() < 1.25
                or ratio < 0.42
                or ratio > 1.8
                or (green > 145).mean() > 0.001
                or shape.mean() > 22
            ):
                o[:, :k] = s[:, :k]
                continue
        if mode == "atlas":
            flat = stripblur((ref.mean(1) < 1.0).astype("float32")[:, None], 24)
            gate = np.clip((flat - 0.35) / 0.48, 0, 1)[:, :, None]

            z += gate * (s[:, :k] - z)
            z += 0.36 * (blur(s[:, :k], 20) - blur(z, 20)).clip(-42, 42)
        if mode in ("detail", "dual"):
            low = blur(z, 12)
            shift = blur(s[:, :k], 12) - low
            z += 0.52 * shift.clip(-39, 39)
        z = smoothjoin(q, z, k)
        o[:, :k] = z
    return orient(result, axis).clip(0, 255).round().astype("uint8")


def auto(edge, x, canvas, backup, axis, k, mode="auto"):
    z = combine(x, canvas, backup, axis, k, mode)
    y = repair7(edge, z, axis, k)
    for p, s, u in [
        (orient(y, axis), orient(z, axis), orient(backup, axis)),
        (orient(y, axis)[:, ::-1], orient(z, axis)[:, ::-1], orient(backup, axis)[:, ::-1]),
    ]:
        if np.array_equal(s[:, :k], u[:, :k]):
            p[:, :k] = u[:, :k]
    return y


def align(x, canvas, a, k):
    src = orient(x, a).astype(np.float32)
    raw = orient(canvas, a).astype(np.float32)
    out = src.copy()
    for q, r, d in [(src, raw, out), (src[:, ::-1], raw[:, ::-1], out[:, ::-1])]:
        z = color(q, r, k)
        d[:, :k] = smoothjoin(q, z, k)
    return orient(out, a).round().clip(0, 255).astype(np.uint8)


def bands(x, a, k):
    v = orient(x, a)
    return np.stack((v[:, :k], v[:, : -k - 1 : -1]))


def bundle(x, canvas, backup, a, k):
    assert np.array_equal(orient(x, a)[:, k:-k], orient(backup, a)[:, k:-k])
    valid = orient(x, a)[:, k:-k]
    ref = np.stack([valid[:, :48], valid[:, :-49:-1]])
    raw = orient(canvas, a)[:, k:-k]
    near = np.stack([raw[:, :48], raw[:, :-49:-1]])
    fixed = align(x, canvas, a, k)
    return np.concatenate(
        (bands(fixed, a, k), bands(backup, a, k), bands(canvas, a, k), ref, near), axis=2
    )


def anchored(x, canvas, backup, a, k):

    q = bundle(x, canvas, backup, a, k)
    selected = combine(x[:, :, ::-1], canvas[:, :, ::-1], backup[:, :, ::-1], a, k, "dual")[
        :, :, ::-1
    ]
    use_b = np.all(bands(selected, a, k) == bands(backup, a, k), axis=(1, 2, 3))
    for j in np.flatnonzero(use_b):
        q[j, :, : 2 * k] = np.concatenate((q[j, :, k : 2 * k], q[j, :, :k]), axis=1)
    return q


def split(t, k):
    h, b, r, c, o = torch.split(t, [k, k, k, 48, 48], dim=3)
    return h, b, r, c, o


def smooth(x, n):
    return F.avg_pool2d(x, n, 1, n // 2, count_include_pad=False)


def res(x, y):
    return F.interpolate(x, size=y.shape[-2:], mode="bilinear", align_corners=False)


def avg(x):
    return F.avg_pool2d(x, 4, 4, ceil_mode=True, count_include_pad=False)


def decompose(t):
    m = smooth(t, 5)
    low = res(smooth(avg(t), 9), t)
    return low, m - low, t - m


class Block(nn.Module):
    def __init__(self, width, dilation=1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(
                width, width, 3, padding=dilation, dilation=dilation, padding_mode="replicate"
            ),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1, padding_mode="replicate"),
        )

    def forward(self, x):
        return x + 0.35 * self.layers(x)


class Mix(nn.Module):
    def __init__(self, mode="bands", hidden=48):
        super().__init__()
        self.mode = mode
        self.net = nn.Sequential(
            nn.Conv2d(24, hidden, 1),
            nn.SiLU(),
            *[Block(hidden, n) for n in (1, 2, 4, 8, 4, 2, 1)],
            nn.Conv2d(hidden, 8 if mode in ("tone", "strict") else 4, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, t, k):
        f, b, r, c, o = split(t, k)
        fl, fm, fh = decompose(f)
        bl, bm, bh = decompose(b)

        def feature(x):
            return torch.log1p(150 * avg(x.abs().mean(1, keepdim=True)))

        def expand(x):
            return x.mean(-1, keepdim=True).expand(-1, -1, -1, coarse.shape[-1])

        coarse = avg(f)
        diff = (coarse - avg(b)).abs()
        local = feature(c - smooth(c, 5))
        ref = expand(avg(c))
        dist = torch.linspace(1.0, 0.0, coarse.shape[-1], device=t.device)[
            None, None, None, :
        ].expand_as(coarse[:, :1])
        green = ((r[:, 1:2] - torch.maximum(r[:, :1], r[:, 2:])) - 0.45).relu()
        inputs = [
            coarse - 0.5,
            avg(b) - 0.5,
            ref - 0.5,
            diff * 3,
            (avg(r) - coarse) * 5,
            feature(fh),
            feature(bh),
            feature(fm),
            feature(bm),
            expand(local),
            expand(feature(o - c)),
            avg(green) * 4,
            dist,
            dist**6,
        ]
        logits = self.net(torch.cat(inputs, 1))
        if self.mode in ("tone", "strict"):
            fields = smooth(avg(logits.float()), 5)
            guide = avg(coarse)
            ref = smooth(guide, 5)
            delta = smooth(avg(avg(b)) - guide, 5).clamp(-0.18, 0.18)
            bias = 0.088 * torch.tanh(fields[:, :3]) + delta * torch.sigmoid(fields[:, 3:4])
            tilt = 0.42 * torch.tanh(fields[:, 4:5])
            contrast = 0.32 * torch.tanh(fields[:, 5:6])
            micro = 0.45 * torch.tanh(fields[:, 6:7])
            chroma = 0.22 * torch.tanh(fields[:, 7:8])
            weight = (0.35 + dist * 5).clamp(max=1)
            ramp = res(weight, f)
            shade = (f - f.mean(1, keepdim=True)) * res(chroma, f)
            change = (
                res(bias, f)
                + res(tilt, f) * (fl - res(ref, f))
                + res(contrast, f) * fm
                + res(micro, f) * fh
                + shade
            )
            if self.mode == "strict":
                change = change.clamp(-0.085, 0.085)
            out = f + change * ramp
            return out.clamp(0, 1), torch.cat((res(bias, f) / 0.42 + 0.5,), 1).clamp(0, 1)
        if self.mode == "side":
            logits = logits.mean((2, 3), keepdim=True)
        s = res(smooth(logits.float(), 3), f)
        if self.mode in ["side", "single"]:
            w = s[:, 0:1].sigmoid()
            y = torch.lerp(b, f, w)
            return y, w
        al, am, ah, g = s.chunk(4, dim=1)
        if self.mode in ("anchor", "unlocked"):
            d = avg(b - f)
            mismatch = smooth((d - smooth(d, 5)).abs().mean(1, keepdim=True), 5)
            mismatch = mismatch + 0.55 * smooth(
                (smooth(d, 5) - smooth(d, 11)).abs().mean(1, keepdim=True), 5
            )
            risk = F.max_pool2d(mismatch, 5, 1, 2)
            cap = res(smooth((1.55 - risk / 0.038).clamp(0, 1), 3), f)
            if self.mode == "unlocked":
                cap = torch.ones_like(cap)
            wb = al.sigmoid()
            wm = (am - 0.25).sigmoid() * cap
            wh = (ah - 0.35).sigmoid() * cap
            diff = bl - fl
            base = fl + wb * (cap * diff + (1 - cap) * diff.clamp(-0.095, 0.095))
            mid = fm + wm * (bm - fm)
            high = (fh + wh * (bh - fh)) * (1 + 0.5 * torch.tanh(g))
            return (base + mid + high).clamp(0, 1), torch.cat((wb, wm, wh), 1)
        low = torch.lerp(bl, fl, al.sigmoid())
        wm = (am + 0.4).sigmoid()
        wh = (ah + 0.5).sigmoid()
        high = torch.lerp(bh, fh, wh) * (1 + 0.5 * torch.tanh(g))
        y = low + torch.lerp(bm, fm, wm) + high
        return y.clamp(0, 1), torch.cat((al.sigmoid(), wm, wh), 1)


def as_tensor(t):
    return torch.as_tensor(np.ascontiguousarray(t), device="cuda").permute(0, 3, 1, 2).float() / 255


def as_rgb(t):
    return (t * 255).clamp(0, 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()


def loadmodel(name):
    config = read(root / name / "setup.json")
    net = Mix(config["mode"])
    net.load_state_dict(load_file(str(root / name / "best.safetensors")))
    return net.cuda().eval()


def compose(x, parts, a, k, edge):
    y = x.copy()
    v = orient(y, a)
    v[:, :k] = parts[0]
    v[:, -k:] = parts[1, :, ::-1]
    if edge is not None:
        y = repair7(edge, y, a, k)
    assert np.array_equal(orient(y, a)[:, k:-k], orient(x, a)[:, k:-k])
    return y


@torch.inference_mode()
def apply(net, edge, x, canvas, backup, a, k):
    fn = anchored if net.mode in ("anchor", "unlocked") else bundle
    features = fn(x, canvas, backup, a, k)
    y, w = net(as_tensor(features), k)
    return compose(x, as_rgb(y), a, k, edge), as_rgb(w)


def harmonic(delta, k):
    n = len(delta)
    freq = np.pi * np.arange(n) / n
    lam = np.arccosh(2 - np.cos(freq))[:, None]
    depth = np.arange(k, 0, -1)[None, :]
    coef = np.cosh(lam * (k + 0.5 - depth)) / np.cosh(lam * (k + 0.5))
    return idct(
        dct(delta, axis=0, norm="ortho")[:, None, :] * coef[:, :, None], axis=0, norm="ortho"
    )


def poisson(x, gen, axis, k):
    def orient(z):
        return z.swapaxes(0, 1) if axis else z

    out = orient(x).astype(float)
    ref = orient(gen).astype(float)
    for a, b in [(out, ref), (out[:, ::-1], ref[:, ::-1])]:
        a[:, :k] = b[:, :k] + harmonic(a[:, k] - b[:, k], k)
    return orient(out).clip(0, 255).round().astype(np.uint8)


def old_dual(edge, x, u, v, a, k):
    return auto(edge, x[:, :, ::-1], u[:, :, ::-1], v[:, :, ::-1], a, k, "dual")[:, :, ::-1].copy()


def sides(x, a, k):
    v = orient(x, a)
    return np.stack((v[:, :k], v[:, -k:]))


def gradient(x, a, k):
    v = orient(x, a).astype("float32")
    return np.stack([v[:, k] - v[:, k - 1], v[:, -k] - v[:, -k - 1]])


def hf(x, a, k):
    g = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return sides(np.abs(g - cv2.GaussianBlur(g, (0, 0), 1.25)), a, k).mean()


def blurred(x, s):
    return cv2.GaussianBlur(x, (0, 0), s)


def line(x, s):
    return cv2.GaussianBlur(x[:, None], (1, 0), sigmaX=0, sigmaY=s)[:, 0]


def texture_features(g):
    v = cv2.cvtColor(g, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(v, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(v, cv2.CV_32F, 0, 1)
    strength = np.hypot(gx, gy)
    a = np.abs(v - blurred(v, 1.25))
    b = np.abs(v - blurred(v, 5))
    c = np.abs(v - blurred(v, 14))
    return np.array(
        [
            v.mean(),
            v.std(),
            v.mean(1).std(),
            v.mean(0).std(),
            a.mean(),
            a.std(),
            b.mean(),
            c.mean(),
            (strength > 128).mean(),
            (strength < 5).mean(),
            (strength > 320).mean(),
            np.abs(gx).mean(),
            np.abs(gy).mean(),
            line(a.mean(1), 15).std(),
            line(v.mean(1), 12).std(),
            (g.max(2) - g.min(2)).mean(),
            np.mean(g < 4),
            np.mean(g > 251),
        ]
    )


def compare(a, b):
    return [
        np.abs(a - b).mean(),
        np.abs(a.mean(1) - b.mean(1)).mean(),
        np.abs(a.mean((0, 1)) - b.mean((0, 1))).mean(),
        np.abs(a[:, :8] - b[:, :8]).mean(),
    ]


def features(f, b, raw, c, over):
    f, b, raw, c, over = [z.astype("float32") for z in [f, b, raw, c, over]]
    near = f[:, ::-1]
    near_b = b[:, ::-1]
    fc, ff, fb = [texture_features(z) for z in (c, f, b)]
    a = np.log(0.1 + ff) - np.log(0.1 + fc)
    d = np.log(0.1 + fb) - np.log(0.1 + fc)
    extra = [
        f.shape[1],
        f.shape[0],
        (raw[:, :, 1] - raw[:, :, [0, 2]].max(2) > 145).mean(),
        *compare(c, over),
        *compare(near, near_b),
    ]
    for p in (near, near_b):
        for size in (1, 8, 48):
            extra.extend(
                [
                    np.abs(p[:, :size] - c[:, :size]).mean(),
                    np.abs(p[:, :size].mean(1) - c[:, :size].mean(1)).mean(),
                ]
            )
    return np.concatenate([fc, ff, fb, a, d, np.abs(a) - np.abs(d), extra])


def sides9(x, u, v, a, k):
    y = bundle(x, u, v, a, k)
    return [np.split(t, [k, 2 * k, 3 * k, 3 * k + 48], 1) for t in y]


def features9(x, u, v, a, k):
    return np.stack([features(*side) for side in sides9(x, u, v, a, k)])


def choose(rank, x, u, v, a, k):
    return rank.predict(features9(x, u, v, a, k)) > 0


def proposed(net, t, k, first):
    if not first:
        f, b, r, c, o = split(t, k)
        t = torch.cat((b, f, r, c, o), 3)
    return as_rgb(net(t, k)[0])


def maskchoice(p, v, a, k):
    return np.any(bands(p, a, k) != bands(v, a, k), axis=(1, 2, 3))


@torch.inference_mode()
def variants(x, u, v, a, k, edge, net, which, rank=None):
    inps = as_tensor(bundle(x, u, v, a, k))
    f = proposed(net, inps, k, True)
    b = proposed(net, inps, k, False)
    fs = compose(x, f, a, k, edge)
    bs = compose(x, b, a, k, edge)
    out = {}
    if "F" in which:
        out["F"] = fs
    if "B" in which:
        out["B"] = bs
    for code in ("D", "R", "H"):
        if code not in which:
            continue
        if code == "D":
            take = maskchoice(old_dual(edge, x, u, v, a, k), v, a, k)
        if code == "R":
            take = choose(rank, x, u, v, a, k)
        if code == "H":
            take = choose(rank, x, u, v, a, k) | maskchoice(old_dual(edge, x, u, v, a, k), v, a, k)
        sides_out = np.where(take[:, None, None, None], bands(fs, a, k), bands(bs, a, k))
        out[code] = compose(x, sides_out, a, k, None)
    return out


def protect(y, m, a, k, level=1.0, show=False):
    base = orient(y, a)
    alt = orient(m, a)
    z = base.copy()
    for b, t, d in [(base, alt, z), (base[:, ::-1], alt[:, ::-1], z[:, ::-1])]:
        delta = t[:, :k].astype(np.float32) - b[:, :k]

        def blur(x, s):
            return cv2.GaussianBlur(x, (0, 0), s, borderType=cv2.BORDER_REPLICATE)

        fine = blur(delta, 1.3)
        mid = blur(delta, 5)
        coarse = blur(delta, 18)
        ac = np.abs(fine - mid).mean(2) + 0.55 * np.abs(mid - coarse).mean(2)
        risk = blur(ac, 4) / 5 + np.abs(coarse).mean(2) / 47
        risk = cv2.dilate(risk, np.ones((13, 13), np.uint8))
        t = blur(np.clip(1.75 - risk / level, 0, 1), 6)[:, :, None]
        if show:
            d[:, :k] = np.rint(t * 255)
        else:
            d[:, :k] = np.clip(np.rint(b[:, :k] + t * delta), 0, 255)
    return orient(z, a)
