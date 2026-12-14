from common import read, put

import numpy as np
from safetensors.torch import load_file
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

import fusion as f


def models(folder):
    def load(name):
        if folder is None:
            return f.loadmodel(name)
        src = folder / name
        net = f.Mix(read(src / "setup.json")["mode"])
        net.load_state_dict(load_file(str(src / "best.safetensors")))
        return net.cuda().eval()

    return load("strict"), load("multiB")


def predict(pair, edge, x, u, v, axis, k):
    strict, multib = pair
    base = f.variants(x, u, v, axis, k, edge, strict, "D")["D"]
    detail = f.apply(multib, edge, x, u, v, axis, k)[0]
    return f.protect(base, detail, axis, k), detail


def pixel_scores(pred, ref, dest, y):
    put(dest, y)
    ssim = np.mean(
        [
            structural_similarity(
                p,
                q,
                channel_axis=2,
                data_range=255,
                gaussian_weights=True,
                sigma=1.5,
                use_sample_covariance=False,
            )
            for p, q in zip(pred, ref)
        ]
    )
    return dict(
        ssim=ssim,
        psnr=peak_signal_noise_ratio(ref, pred, data_range=255),
        mae=np.abs(pred.astype(np.int16) - ref).mean(),
    )
