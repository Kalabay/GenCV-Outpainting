import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from common import weights

sys.path.insert(0, str(weights / "lib2"))
from diffusers import AutoencoderKL, DPMSolverMultistepScheduler, UNet2DConditionModel
from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
from transformers import CLIPTextModel, CLIPTokenizer

DEV = "cuda"
DT = torch.bfloat16
BASE = weights / "sd15"
OUT = weights / "run01"
positive = "a photograph of an empty background, continuous surface, unobstructed view, realistic textures, sharp focus, ambient lighting"
negative = "extra objects, another product, duplicates, clutter, props, new objects, decorations, text, letters, logo, watermark, blur, grain, illustration"


def load_components():
    tokenizer = CLIPTokenizer.from_pretrained(BASE / "tokenizer", local_files_only=True)
    clip = CLIPTextModel.from_pretrained(BASE / "text_encoder", local_files_only=True).eval()
    tokens = tokenizer([""], padding="max_length", max_length=77, return_tensors="pt").input_ids
    with torch.no_grad():
        ctx = clip(tokens)[0].to(DEV, DT)
    del clip
    vae = (
        AutoencoderKL.from_pretrained(BASE / "vae", torch_dtype=DT, local_files_only=True)
        .requires_grad_(False)
        .eval()
        .to(DEV)
    )
    model = (
        UNet2DConditionModel.from_pretrained(BASE / "unet", torch_dtype=DT, local_files_only=True)
        .requires_grad_(False)
        .eval()
        .to(DEV)
    )
    assert model.config.in_channels == 9
    return vae, model, ctx


def adapter(model):
    cfg = LoraConfig(
        r=8,
        lora_alpha=8,
        init_lora_weights="gaussian",
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
    )
    model.add_adapter(cfg)
    params = []
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
            params.append(p)

    return params


def tensor(x):
    return (
        torch.as_tensor(np.ascontiguousarray(x), device=DEV)
        .permute(0, 3, 1, 2)
        .float()
        .div(127.5)
        .sub(1)
        .to(DT)
    )


def encode(vae, x):
    return vae.encode(x).latent_dist.mode() * vae.config.scaling_factor


def apply(net, name):
    vae, model, ctx = net
    if name == "base":
        if getattr(model, "peft_config", None):
            model.disable_adapters()
    else:
        if not getattr(model, "peft_config", None):
            adapter(model)
        state = load_file(str(OUT / ("lora_" + name + ".safetensors")))
        result = set_peft_model_state_dict(model, state)
        assert not result.unexpected_keys and not any("lora_" in k for k in result.missing_keys)
        model.enable_adapters()
        assert all(
            torch.equal(t.cpu(), state[k]) for k, t in get_peft_model_state_dict(model).items()
        )
    model.eval()


@torch.inference_mode()
def prompts():
    tok = CLIPTokenizer.from_pretrained(BASE / "tokenizer", local_files_only=True)
    clip = CLIPTextModel.from_pretrained(BASE / "text_encoder", local_files_only=True).eval()
    ids = tok(
        [negative, positive], padding="max_length", max_length=77, return_tensors="pt"
    ).input_ids
    return clip(ids)[0].to("cuda", DT)


def resize(img, m, long):
    h, w = m.shape
    scale = long / max(h, w)
    wh = (8 * round(w * scale / 8), 8 * round(h * scale / 8))
    return cv2.resize(img, wh, interpolation=cv2.INTER_CUBIC), cv2.resize(
        m, wh, interpolation=cv2.INTER_NEAREST
    )


@torch.inference_mode()
def diffuse(net, x, m, seed, long=768, start=6, steps=18, strength=3.0):
    vae, model, context = net
    img, mask = resize(x, m, long)
    ma = torch.tensor(mask, device="cuda", dtype=DT)[None, None]
    val = tensor(img[None])
    v, cond = encode(vae, torch.cat([val, val * (1 - ma)])).chunk(2)
    small = F.interpolate(ma, size=cond.shape[-2:])
    sched = DPMSolverMultistepScheduler.from_pretrained(
        BASE / "scheduler", local_files_only=True, algorithm_type="dpmsolver++", solver_order=2
    )
    sched.set_timesteps(steps, device="cuda")
    sched.set_begin_index(start)
    noise = torch.randn(
        cond.shape, device="cuda", generator=torch.Generator(device="cuda").manual_seed(seed)
    )
    z = sched.add_noise(v.float(), noise, sched.timesteps[start : start + 1])
    for t in sched.timesteps[start:]:
        data = torch.cat([z.to(DT), small, cond], 1).repeat(2, 1, 1, 1)
        with torch.autocast("cuda", dtype=DT):
            neg, pos = model(data, t, context).sample.float().chunk(2)
        eps = neg + strength * (pos - neg)
        z = sched.step(eps, t, z).prev_sample
    result = vae.decode((z / vae.config.scaling_factor).to(DT)).sample
    assert torch.isfinite(result).all()
    result = (
        ((result[0].float() + 1) * 127.5)
        .clamp(0, 255)
        .round()
        .byte()
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )
    return cv2.resize(result, (x.shape[1], x.shape[0]), interpolation=cv2.INTER_AREA)


def finish(draft, detail, mask):
    dist = cv2.distanceTransform(mask.astype("uint8"), cv2.DIST_L1, 3)
    weight = np.clip((dist - 1) / 16, 0, 1)[:, :, None]
    return np.rint(draft * (1 - weight) + detail * weight).astype("uint8")


def clean(sd, draft, m, seed):
    return finish(draft, diffuse(sd, draft, m, seed, long=704, start=3, steps=17, strength=3), m)


def scene():
    net = load_components()
    apply(net, "final")
    return (*net[:2], prompts())
