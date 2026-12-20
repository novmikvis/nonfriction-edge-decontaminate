"""Colour decontamination (despill) of semi-transparent edges, e.g. hair on a bright background.

Stage 1 - foreground estimation: solve I = a*F + (1-a)*B for a smooth F.
  ml          : multi-level foreground estimation (Germer et al. 2020), torch port of PyMatting
  blur_fusion : approximate fast foreground colour estimation (Forte 2021)
Stage 2 - core extend: clean colours of the opaque core are spread outward with a push-pull
  pyramid. An edge pixel is replaced only where it lies on the colour line core -> local
  background (core colour plus spill); otherwise the stage-1 estimate is kept.
"""

import torch
import torch.nn.functional as F

import comfy.model_management as mm

from .foreground_ml import estimate_foreground_ml


def _box(x, r):
    return F.avg_pool2d(F.pad(x, (r, r, r, r), mode="replicate"), 2 * r + 1, 1)


def _blur_fusion(img, fg, bg, a, r):
    fg_blur = _box(fg * a, r) / (_box(a, r) + 1e-5)
    bg_blur = _box(bg * (1 - a), r) / (_box(1 - a, r) + 1e-5)
    out = fg_blur + a * (img - a * fg_blur - (1 - a) * bg_blur)
    return out.clamp(0, 1), bg_blur


def estimate_fg_blur_fusion(img, a):
    fg, bg = _blur_fusion(img, img, img, a, 90)
    return _blur_fusion(img, fg, bg, a, 6)[0]


def estimate_fg_ml(img, a):
    return estimate_foreground_ml(img, a).clamp(0, 1)


def push_pull(color, w, eps=1e-6):
    """Fill `color` everywhere from pixels weighted by `w` (pyramid push-pull inpaint)."""
    levels = []
    c, ww = color * w, w
    while min(c.shape[-2:]) > 2:
        levels.append((c, ww))
        c = F.avg_pool2d(c, 2, ceil_mode=True)
        ww = F.avg_pool2d(ww, 2, ceil_mode=True)
    out = c / (ww + eps)
    for c, ww in reversed(levels):
        up = F.interpolate(out, size=c.shape[-2:], mode="bilinear", align_corners=False)
        known = (ww > eps).float() * ww.clamp(max=1.0)
        out = (c / (ww + eps)) * known + up * (1 - known)
    return out


_LUMA = (0.2126, 0.7152, 0.0722)


def _luma(x):
    return (x * x.new_tensor(_LUMA).view(1, 3, 1, 1)).sum(1, keepdim=True)


def _band_background(img, a):
    """Background colour estimated from low, non-zero alpha (where the real composite is visible)."""
    w = ((a > 0.003) & (a < 0.35)).float() * (1 - a) ** 2
    return _box(push_pull(img, w), 8)


def clean_transparent_rgb(img, a, mode):
    """Replace RGB under alpha 0 when it is a flat fill colour instead of real background.

    Foreground estimation reads that colour as background and unmixes it into the
    complementary colour (a magenta fill gives a green tint in the strands).
    """
    if mode == "keep":
        return img
    zero = (a < 0.003).float()
    band = ((a >= 0.003) & (a < 0.2)).float()
    bg = _band_background(img, a)
    if mode == "auto":
        out = []
        for i in range(img.shape[0]):
            z, bd = zero[i, 0] > 0, band[i, 0] > 0
            if z.sum() < 64 or bd.sum() < 64:
                out.append(img[i])
                continue
            px = img[i][:, z]
            flat = px.std(1).mean() < 0.1
            differs = (px.median(1).values - img[i][:, bd].mean(1)).norm() > 0.08
            out.append(img[i] * (1 - zero[i]) + bg[i] * zero[i] if flat and differs else img[i])
        return torch.stack(out)
    return img * (1 - zero) + bg * zero


def _segment_residual(fg, c, b):
    """Distance from fg to the colour line c -> b (fg explained as c contaminated by b)."""
    d = b - c
    t = (((fg - c) * d).sum(1, keepdim=True) / ((d * d).sum(1, keepdim=True) + 1e-4)).clamp(0, 1)
    return ((fg - (c + t * d)) ** 2).sum(1, keepdim=True).sqrt()


def core_extend(img, fg, a, strength, core_threshold, core_erode, max_brighten,
                gate_tolerance=0.08, min_ratio=0.35):
    core = (a >= core_threshold).float()
    if core_erode > 0:
        core = -F.max_pool2d(-core, 2 * core_erode + 1, 1, core_erode)
    bg = _band_background(img, a)
    fill = _box(push_pull(fg, core), 2)
    # Where fg is not core colour + background spill, the nearest core belongs to another
    # object (e.g. a red shirt next to blond strands), so fg is kept.
    r = _box(_segment_residual(fg, fill, bg), 2)
    g = torch.exp(-r ** 2 / (2 * gate_tolerance ** 2))
    ratio = (_luma(fg) / _luma(fill).clamp(min=1e-3)).clamp(min_ratio, max_brighten)
    target = (fill * ratio).clamp(0, 1)
    core_soft = _box(core, max(core_erode, 1)) * core
    w = strength * (1 - core_soft) * g
    return fg * (1 - w) + target * w


class NonFrictionEdgeDecontaminate:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "RGB or RGBA. RGBA alpha is used when no mask is connected."}),
                "method": (["ml", "blur_fusion"], {"default": "ml", "tooltip": "ml: best quality. blur_fusion: faster, rougher approximation."}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Replace edge colours with the extended opaque-core colour. 0 = foreground estimate only, 1 = full decontamination."}),
                "core_threshold": ("FLOAT", {"default": 0.97, "min": 0.5, "max": 0.999, "step": 0.005, "tooltip": "Alpha above which pixels count as clean opaque core."}),
                "core_erode": ("INT", {"default": 3, "min": 0, "max": 32, "tooltip": "Shrink the core by N px so contaminated rim pixels are not used as colour sources."}),
                "max_brighten": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 2.0, "step": 0.05, "tooltip": "Edge pixels may be at most this bright relative to the local core colour. Raise to keep rim-light glints."}),
                "spill_tolerance": ("FLOAT", {"default": 0.08, "min": 0.01, "max": 0.5, "step": 0.01, "tooltip": "How far an edge colour may sit from the line 'core colour + background' and still be replaced. Higher = more aggressive; too high lets neighbouring objects (e.g. a red shirt) bleed into strands."}),
            },
            "optional": {
                "transparent_rgb": (["auto", "replace", "keep"], {"default": "auto", "tooltip": "RGB under alpha 0. Some models store a flat fill colour there (Qwen RGBA: magenta, RMBG-3: grey), which turns into a tint. auto: replace it when it clearly differs from the edge background; keep: trust it (real photo + mask)."}),
                "mask": ("MASK", {"tooltip": "Foreground alpha (1 = subject). Overrides the image alpha."}),
                "invert_mask": ("BOOLEAN", {"default": False, "tooltip": "Enable for masks from LoadImage / SplitImageWithAlpha (they are 1 - alpha)."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "MASK")
    RETURN_NAMES = ("rgba", "rgb", "alpha")
    FUNCTION = "run"
    CATEGORY = "nonfriction"

    def run(self, image, method, strength, core_threshold, core_erode, max_brighten, spill_tolerance=0.08,
            transparent_rgb="auto", mask=None, invert_mask=False):
        dev = mm.get_torch_device()
        img = image[..., :3].permute(0, 3, 1, 2).to(dev, torch.float32)
        if mask is not None:
            a = mask.to(dev, torch.float32)
            if a.dim() == 2:
                a = a[None]
            if invert_mask:
                a = 1 - a
            a = a[:, None]
            if a.shape[-2:] != img.shape[-2:]:
                a = F.interpolate(a, size=img.shape[-2:], mode="bilinear", align_corners=False)
            if a.shape[0] != img.shape[0]:
                a = a.expand(img.shape[0], -1, -1, -1)
        elif image.shape[-1] == 4:
            a = image[..., 3:4].permute(0, 3, 1, 2).to(dev, torch.float32)
        else:
            raise ValueError("Decontaminate Edge Colors: connect a mask or pass an RGBA image.")
        a = a.clamp(0, 1)
        img = clean_transparent_rgb(img, a, transparent_rgb)

        fg = estimate_fg_ml(img, a) if method == "ml" else estimate_fg_blur_fusion(img, a)

        if strength > 0:
            fg = core_extend(img, fg, a, strength, core_threshold, core_erode, max_brighten, spill_tolerance)

        rgb = fg.clamp(0, 1).permute(0, 2, 3, 1).cpu()
        alpha = a[:, 0].cpu()
        rgba = torch.cat([rgb, alpha[..., None]], dim=-1)
        return (rgba, rgb, alpha)


NODE_CLASS_MAPPINGS = {"NonFrictionEdgeDecontaminate": NonFrictionEdgeDecontaminate}
NODE_DISPLAY_NAME_MAPPINGS = {"NonFrictionEdgeDecontaminate": "Decontaminate Edge Colors"}
