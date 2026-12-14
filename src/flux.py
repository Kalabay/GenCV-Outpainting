import cv2
import numpy as np
import torch
from diffusers import (
    AutoencoderKLFlux2,
    FlowMatchEulerDiscreteScheduler,
)
from diffusers import Flux2KleinPipeline as Pipe
from diffusers import Flux2Transformer2DModel as Denoise
from diffusers.loaders.lora_conversion_utils import (
    _convert_non_diffusers_flux2_lora_to_diffusers,
)
from PIL import Image
from safetensors.torch import load_file


from common import weights

root = weights / "round7"
models = root / "flux"
project = root.parent
dtype = torch.bfloat16
torch.set_num_threads(5)
cv2.setNumThreads(1)


def embed():
    return load_file(str(root / "text.safetensors"), device="cuda")


@torch.no_grad()
def fuse(net, scale=1.1, check=False):
    st = load_file(str(root / "adapter/flux-outpaint-lora.safetensors"))
    assert all(k.startswith("base_model.model.") for k in st)
    conv = _convert_non_diffusers_flux2_lora_to_diffusers(
        {k.replace("base_model.model.", "diffusion_model."): v for k, v in st.items()}
    )
    count = 0
    for name, w in net.named_parameters():
        key = "transformer." + name[:-7] + ".lora_A.weight"
        if key not in conv:
            continue
        a = conv.pop(key)
        b = conv.pop(key.replace("lora_A", "lora_B"))
        assert w.shape == (b.shape[0], a.shape[1]) and a.shape[0] == b.shape[1]
        if not check:
            w.copy_(torch.addmm(w.float(), b.cuda().float(), a.cuda().float(), alpha=scale))
        count += 1
    assert not conv, list(conv)[:6]


def load(scale=1.1):
    text = embed()
    net = (
        Denoise.from_pretrained(models / "transformer", torch_dtype=dtype, local_files_only=True)
        .eval()
        .to("cuda")
    )
    if scale:
        fuse(net, scale)
    vae = (
        AutoencoderKLFlux2.from_pretrained(models / "vae", torch_dtype=dtype, local_files_only=True)
        .eval()
        .to("cuda")
    )
    sched = FlowMatchEulerDiscreteScheduler.from_pretrained(
        models / "scheduler", local_files_only=True
    )
    pipe = Pipe(
        transformer=net,
        vae=vae,
        text_encoder=None,
        tokenizer=None,
        scheduler=sched,
        is_distilled=True,
    )
    pipe.set_progress_bar_config(disable=True)
    return pipe, text


def view(x, axis):
    return x.swapaxes(0, 1) if axis else x


def size(h, w, long):
    scale = min(long / max(h, w), 1000 / (h * w) ** 0.5)
    return max(96, round(w * scale / 16) * 16), max(96, round(h * scale / 16) * 16)


@torch.inference_mode()
def generate(net, x, axis, l, r, seed, long=896, prompt=0, steps=4):
    pipe, text = net
    v = view(x, axis)
    h, w = v.shape[:2]
    W, H = size(h, w, long)
    left, right = round(l * W / w), round(r * W / w)
    if l:
        left = max(1, left)
    if r:
        right = max(1, right)
    assert W - left - right >= 64
    canvas = np.zeros((H, W, 3), np.uint8)
    canvas[:] = (0, 255, 0)
    canvas[:, left : W - right] = cv2.resize(
        v[:, l : w - r],
        (W - left - right, H),
        interpolation=cv2.INTER_AREA if W < w else cv2.INTER_CUBIC,
    )
    ref = Image.fromarray(np.ascontiguousarray(view(canvas, axis)))
    y = pipe(
        image=ref,
        prompt_embeds=text[str(prompt)],
        height=ref.height,
        width=ref.width,
        num_inference_steps=steps,
        guidance_scale=1.0,
        generator=torch.Generator(device="cuda").manual_seed(seed),
    ).images[0]
    return view(
        cv2.resize(
            view(np.asarray(y), axis),
            (w, h),
            interpolation=cv2.INTER_AREA if W > w else cv2.INTER_CUBIC,
        ),
        axis,
    ).copy()


def two(net, x, a, k, seed):
    v = view(x, a)
    mid = v.shape[1] // 2
    assert mid >= k + 56
    first = generate(net, view(v[:, :-k], a), a, k, 0, seed, long=1024)
    center = v.copy()
    center[:, :k] = view(first, a)[:, :k]
    second = generate(net, view(center, a), a, 0, k, seed + 10000, long=1024)
    canvas = view(second, a).copy()
    canvas[:, :mid] = view(first, a)[:, :mid]
    return view(canvas, a)
