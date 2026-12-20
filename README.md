# Decontaminate Edge Colors for ComfyUI

This ComfyUI node removes background color halos from semi-transparent edges (hair, people, objects, fabric) after background removal. It corrects edge colors without changing alpha transparency. Other tools call this despill, defringe, or color decontamination.

> **Provided as is.** I built this node [for my own work](https://github.com/user-attachments/assets/11bb100c-4490-412c-8147-77869d06d567) and tested mostly on hair and product photos. Support, fixes, and PR reviews are not guaranteed. See [LICENSE](LICENSE) for full terms.

![Edge cleanup with Decontaminate Edge Colors after extracting the subject with RMBG-3.0](media/despill-rmbg3-demo.webp)

_Left (A): Raw RMBG-3.0 output with edge halos. Right (B): Cleaned with Decontaminate Edge Colors._

## Install

1. Go to custom nodes folder
```bash
cd ComfyUI/custom_nodes
```
2. Clone the repo
```bash
git clone https://github.com/novmikvis/nonfriction-edge-decontaminate
```

You can also use **Install via Git URL** in ComfyUI Manager with the same URL. Restart ComfyUI, then find the node under **nonfriction → Decontaminate Edge Colors**.

## Usage

![Example workflow: Load Image → Remove Background (RMBG, BEN3) → Decontaminate Edge Colors → Save Image](example_workflows/rmbg-ben3-despill.png)

Drag [example_workflows/rmbg-ben3-despill.png](example_workflows/rmbg-ben3-despill.png) into ComfyUI to load the example, then select your own image. The example requires [ComfyUI-RMBG](https://github.com/1038lab/ComfyUI-RMBG).

* **Inputs:** Connect an RGBA cutout to `image` (uses its alpha channel), or connect an RGB image plus a `mask` (`1` = subject, `0` = background). A connected `mask` overrides image alpha. Set `invert_mask` to `true` to flip a connected mask (does not affect image alpha).
* **Outputs:** Use `rgba` (`IMAGE`) for the finished cutout, or `rgb` (`IMAGE`) and `alpha` (`MASK`) separately.

## Parameters

Start with the defaults and adjust only if you see artifacts.

| Setting | Default (Range) | What it does |
|---|---|---|
| `transparent_rgb` | `auto` (`auto`, `replace`, `keep`) | Handles hidden RGB values in transparent pixels. `auto` replaces flat fills that differ from edge pixels; `replace` always fills from nearby edges; `keep` leaves original RGB untouched (best for an original photo with a separate mask). |
| `method` | `ml` (`ml`, `blur_fusion`) | Foreground color estimator. `ml` solves across multiple resolutions for accuracy; `blur_fusion` uses local averages and runs faster with rougher edges. |
| `strength` | `1.0` (`0.0–1.0`) | Blends core-color cleanup (Step 3) over the Step 2 estimate. `0.0` skips Step 3. |
| `core_threshold` | `0.97` (`0.5–0.999`) | Minimum opacity for a pixel to count as part of the solid subject core. |
| `core_erode` | `3` (`0–32 px`) | Pixels trimmed inward from the core edge before sampling colors. |
| `max_brighten` | `1.0` (`0.5–2.0`) | Caps how much the core color can brighten relative to its original value. |
| `spill_tolerance` | `0.08` (`0.01–0.5`) | RGB distance threshold (`0.08` ≈ `20/255`) for matching an edge pixel to a mix of local core and background colors. Higher values correct more aggressively. |

### Quick fixes

| Problem | Fix |
|---|---|
| Mask from `LoadImage` or `SplitImageWithAlpha` is inverted | Set `invert_mask` to `true` (those nodes use `1` for background). |
| Green tint in fine strands | Set `transparent_rgb` to `auto`. |
| Hair highlights or rim light look dull | Raise `max_brighten` to `1.2–1.5` (may keep some old background light). |
| Color from a nearby object bleeds into strands | Lower `spill_tolerance` to `0.04–0.06`. |
| Halo remains on outer strands | Raise `spill_tolerance` slightly. Above `~0.12`, watch for color bleed from nearby objects (such as a red shirt bleeding into blond hair). |
| Thin subject has too few core pixels | Lower `core_threshold` to `0.9`. |
| Core still holds background color | Raise `core_threshold` to `0.99`. |
| Halo sits along the core boundary | Increase `core_erode` to `8–16 px`. |

## Comparison with Refine Foreground (ComfyUI-RMBG)

![The same RMBG cutout of hair against a blue sky: plain output, with Refine Foreground, and with this node, on teal and on white](media/refine-foreground-comparison.jpg)

In ComfyUI-RMBG 3.5.1, **Refine Foreground** (`refine_foreground` in `py/AILab_RMBG.py`) multiplies edge colors by the mask. That darkens thin strands but leaves sky blue inside them, making hair look grey on white. This node estimates the actual hair color instead. All three columns above use the same RMBG cutout.

## How it works

1. **Clean transparent pixels** — Replaces flat hidden fills (like magenta) in transparent pixels with background colors sampled from barely visible edges so they do not skew Step 2.
   ![Hidden RGB in a Qwen-Image RGBA cutout. Grey replaces the purple fill around the hair.](media/how-it-works-step1.jpg)

2. **Estimate foreground color** — Separates subject and background colors in semi-transparent pixels using opacity and neighboring pixels.
   ![Against teal, the fine strands look less pale after step 2.](media/how-it-works-step2.jpg)

3. **Extend core color** — Samples colors from the eroded opaque core and blends them into edges that still resemble a core-plus-background mix.
   ![The pale fringe along the outer strands turns a darker brown after step 3.](media/how-it-works-step3.jpg)

## License and credits

Apache License 2.0 — see [LICENSE](LICENSE) or <https://www.apache.org/licenses/LICENSE-2.0>.

**Algorithms**
* T. Germer, T. Uelwer, S. Conrad, S. Harmeling. "[Fast Multi-Level Foreground Estimation](https://arxiv.org/abs/2006.14970)", ICPR 2020. Ported to PyTorch from [PyMatting](https://github.com/pymatting/pymatting) (MIT License; original copyright kept in [foreground_ml.py](foreground_ml.py)).
* M. Forte. "[Approximate Fast Foreground Colour Estimation](https://doi.org/10.1109/ICIP42928.2021.9506164)", ICIP 2021 ([reference code](https://github.com/Photoroom/fast-foreground-estimation)). Reimplemented from the paper.

**Image credits**
* [street photo of a red-haired woman](https://www.shutterstock.com/image-photo/street-photo-young-girl-against-city-1952820865) by Look Studio (Shutterstock), cutout via Qwen-Image.
* [woman in a field](https://www.pexels.com/photo/a-woman-in-black-tank-top-in-the-field-11721681) (Pexels, cropped).
* [woman under a blue sky](https://www.pexels.com/photo/woman-standing-under-blue-sky-1256888) (Pexels, cropped).
