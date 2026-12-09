<p align="center">
  <img src="assets/banner.png" width="100%" alt="PVI-DPO: perceptual video inpainting (AAAI 2027)">
</p>

<p align="center">
  <a href="https://jiahuang-ai.github.io/PVI-DPO/"><img src="https://img.shields.io/badge/Project_page-7c6cff?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project page"></a>
  <a href="https://huggingface.co/JiaHuang01/PVI-DPO"><img src="https://img.shields.io/badge/Weights-JiaHuang01%2FPVI--DPO-3dd6f5?style=for-the-badge&logo=huggingface&logoColor=white" alt="Weights"></a>
  <a href="#-web-app"><img src="https://img.shields.io/badge/Web_app-Gradio-ff5c7a?style=for-the-badge&logo=gradio&logoColor=white" alt="Web app"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-1f2840?style=for-the-badge" alt="License"></a>
</p>

<p align="center">
  🌐 <b>Project page:</b> <a href="https://jiahuang-ai.github.io/PVI-DPO/">https://jiahuang-ai.github.io/PVI-DPO/</a>
</p>

<p align="center">
  <b>Jia Huang</b><sup>1*</sup> · <b>Hongyou Zhou</b><sup>2*</sup> · <b>Qi Huang</b><sup>3</sup> · <b>Hongbin Liu</b><sup>4</sup> · <b>Zhengqi Sun</b><sup>5</sup> · <b>Lumin Xu</b><sup>6†</sup><br>
  <sup>1</sup>Columbia University · <sup>2</sup>Technische Universität Berlin · <sup>3</sup>University of Chicago<br>
  <sup>4</sup>Xi'an Jiaotong-Liverpool University · <sup>5</sup>Peking University · <sup>6</sup>The Chinese University of Hong Kong<br>
  <sub><sup>*</sup>Equal contribution · <sup>†</sup>Corresponding author</sub>
</p>

<p align="center">
  <img src="assets/hero.gif" width="100%" alt="Object removal: input with the tennis player and the player's shadow masked, and the PVI-DPO result">
  <br>
  <sub>Zero-shot object removal on a DAVIS clip: the player and the player's shadow are masked (left), and PVI-DPO
  fills in the banner, wall and court behind them (right).</sub>
</p>

**PVI-DPO** fills missing or unwanted regions of a video with sharp, plausible detail that blends into
the surrounding frame and stays stable over time. It is a diffusion video inpainter post-trained with
**region-aware, winner-safe direct preference optimization** (AAAI 2027), and it ships as a command-line
tool, a Python package and a web app.

- 🧩 **Background restoration** of missing or damaged regions. This is what the model was trained for.
- 🫥 **Object removal** from an object mask, zero-shot: the model was never trained for it.
- 🏷️ **Overlay removal** (timestamps, logos, captions) from a single mask image.
- 🖱️ **Click to select** an object in the web app, tracked through the video with SAM 2.
- 🎞️ **Full-resolution output** with the original frame rate and audio; **12 GB GPUs** are enough.

## 🧩 Background restoration

Left: the input, where the hatched regions are missing (the model never sees these pixels). Right: PVI-DPO.

<p align="center"><img src="assets/restore/1.gif" width="100%"></p>
<p align="center"><img src="assets/restore/2.gif" width="100%"></p>

The [project page](https://jiahuang-ai.github.io/PVI-DPO/) compares these results with the ground truth
using a draggable slider.

## 🫥 Object removal, zero-shot

PVI-DPO is trained only for background restoration. Given an object mask, it also removes the object and
continues the background behind it.

<p align="center"><img src="assets/remove/1.gif" width="100%"></p>
<p align="center"><img src="assets/remove/2.gif" width="100%"></p>

To remove a shadow or a reflection as well, include it in the mask (top: person, kite board and shadow).

## 🏷️ Timestamps and logos

A fixed region needs only one mask image, used for every frame. Here we burned a camera timestamp (bottom
left) and a channel logo (top right) into a DAVIS clip.

<p align="center"><img src="assets/overlay.gif" width="100%"></p>

```bash
pvi-dpo -i examples/overlay/video.mp4 -m examples/overlay/mask.png -o results/overlay.mp4
```

## 📊 Benchmarks

Background restoration on 50 DAVIS and 507 YouTube-VOS videos, with the same frames, masks and resolution
for every method (from the paper). Best per column in **bold**.

| | Method | DAVIS SSIM↑ | PSNR↑ | DINO-D↓ | LPIPS-D↓ | VFID↓ | YT-VOS SSIM↑ | PSNR↑ | DINO-D↓ | LPIPS-D↓ | VFID↓ |
|---|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Propagation | E2FGVI | 0.9599 | 32.238 | 0.0366 | 0.0417 | 1.2014 | 0.9641 | 33.044 | 0.0397 | 0.0412 | 1.3232 |
| | FGT | 0.9607 | 32.368 | 0.0399 | 0.0401 | 1.3783 | 0.9638 | 32.829 | 0.0439 | 0.0414 | 1.4300 |
| | ProPainter | **0.9664** | **35.221** | 0.0265 | 0.0496 | 0.9509 | **0.9715** | **35.368** | 0.0366 | 0.0379 | 0.9693 |
| Generative | FloED | 0.9356 | 28.239 | 0.0464 | 0.0536 | 1.5434 | 0.9414 | 28.242 | 0.0578 | 0.0603 | 1.6747 |
| | VACE | 0.9431 | 28.437 | 0.0655 | 0.0563 | 1.8140 | 0.9466 | 27.628 | 0.0617 | 0.0610 | 1.7531 |
| | COCOCO | 0.9437 | 28.837 | 0.0452 | 0.0467 | 2.0420 | 0.9491 | 28.453 | 0.0540 | 0.0523 | 1.8669 |
| | VideoPainter | 0.9459 | 29.809 | 0.0507 | 0.0582 | 1.5732 | 0.9514 | 29.618 | 0.0562 | 0.0623 | 1.5518 |
| | DiffuEraser | 0.9475 | 30.532 | 0.0380 | 0.0451 | 1.2945 | 0.9538 | 30.479 | 0.0422 | 0.0466 | 1.3256 |
| **Ours** | **PVI-DPO** | 0.9568 | 33.086 | **0.0193** | **0.0351** | **0.9417** | 0.9636 | 33.494 | **0.0261** | **0.0356** | **0.9462** |

Propagation methods copy visible pixels and keep the highest PSNR; PVI-DPO has the best perceptual
(DINO-D, LPIPS-D) and distributional (VFID) scores. In a human study, 15 external raters made 450
five-way choices on clips from 30 DAVIS videos and picked PVI-DPO as the best restoration in
**49.6%** of trials (95% CI 45.0–54.2%; chance 20%).

## ⚙️ Get started

```bash
git clone https://github.com/jiahuang-ai/PVI-DPO.git && cd PVI-DPO
conda create -n pvi-dpo python=3.10 -y && conda activate pvi-dpo
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # pick your CUDA
pip install -e .              # inference + command line
pip install -e ".[sam]"       # + web app with click-to-track (SAM 2, needs torch >= 2.5.1)
```

Checkpoints are fetched on first use (about 5 GB) from
[🤗 JiaHuang01/PVI-DPO](https://huggingface.co/JiaHuang01/PVI-DPO), Stable Diffusion 1.5 (text encoder,
tokenizer and scheduler config only), `sd-vae-ft-mse` and the ProPainter release. To download them ahead of
time, or to keep them in one folder: `pvi-dpo --download-only --weights-dir ./weights`.

**Command line**

```bash
pvi-dpo -i examples/restore/video.mp4 -m examples/restore/mask.mp4 -o results/restore.mp4 --comparison
```

The mask can be a video, a folder of PNGs, or one image for a fixed region (white = fill).

<details>
<summary><b>All options</b></summary>

| Option | Default | Meaning |
|---|---|---|
| `-i, --video` | | Input video file or folder of frames |
| `-m, --mask` | | Mask video, folder of masks, or one image (white = fill) |
| `-o, --output` | `results/result.mp4` | Output video |
| `--steps` | 6 | Denoising steps |
| `--seed` | 42 | Random seed (`-1` for random) |
| `--dilation` | 4 | Grow the mask by N pixels; increase it if a thin outline of an object remains |
| `--max-size` | 960 | Longest side used for processing; the result is pasted back at full resolution |
| `--max-frames` | all | Process only the first N frames |
| `--fps` | 24 | Frame rate for frame-folder input |
| `--no-blend` | off | Hard mask edges instead of feathered compositing |
| `--processing-resolution` | off | Save at processing resolution instead of the input resolution |
| `--comparison` | off | Also save an *input + mask · result* video |
| `--save-frames` | off | Also save PNG frames |
| `--save-prior` | off | Also save the ProPainter prior |
| `--weights` | Hub | PVI-DPO weights: Hub repo id or local folder |
| `--weights-dir` | HF cache | Keep all checkpoints in this folder (or set `PVI_DPO_WEIGHTS`) |
| `--device` | auto | `cuda`, `cuda:1`, `cpu`, ... |
| `--no-offload` | off | Keep all models on the GPU (a few seconds faster per video, ~5 GB more GPU memory) |
| `--download-only` | | Download all checkpoints and exit |

</details>

**Python**

```python
from pvi_dpo import PVIDPOPipeline

pipe = PVIDPOPipeline.from_pretrained()            # downloads checkpoints on first use
result = pipe("video.mp4", "mask.mp4")             # mask: video, folder, image, or list of arrays
result.save("result.mp4")                          # keeps the original audio
frames = result.frames                             # list of HxWx3 uint8 RGB arrays
```

`pipe(...)` also accepts lists of frames and masks (NumPy arrays or PIL images) and the keyword arguments
`num_inference_steps`, `seed`, `mask_dilation`, `max_size`, `max_frames`, `blend` and `keep_resolution`.

## 🖥 Web app

```bash
pip install -e ".[sam]"   # once: web app + click-to-track (skip if already done in "Get started")
python app.py            # http://localhost:7860   (add --share for a public link)
```

The app runs on your own machine and uses your own GPU (see [Hardware](#-hardware)); videos are not sent to any server.
Model weights are downloaded on the first start.

<img src="assets/demo.jpg" width="100%" alt="Web app: click an object, track it, inpaint">

Mark the region in one of three ways: **click an object** on the first frame (add clicks until the whole
object is selected; SAM 2 then tracks it), **brush a fixed region** such as a logo, or **upload a mask**.

## 💾 Hardware

Peak GPU memory (PyTorch, default settings, `torch 2.5.1`, RTX 3090 with a per-process limit of 11.1 GB to
imitate a 12 GB card):

| Input | `--max-size` | Processed at | Peak GPU memory |
|---|:-:|:-:|:-:|
| 854×480, 70 frames | 960 | 848×480 | 9.5 GB |
| 854×480, 70 frames | 640 | 640×352 | 7.7 GB |
| 1280×720, 100 frames | 960 | 768×432 (automatic retry) | 11.0 GB |
| 1280×720, 100 frames | 640 | 640×360 | 7.9 GB |

- Memory hardly grows with video length: the diffusion model works on 22-frame windows and the prior on
  50-frame chunks.
- If a video does not fit, the pipeline retries at a smaller processing size by itself (960 → 768 → 640 →
  512) and still writes the result at the input resolution. With a 7 GB limit, a 480p clip ran at 512 px,
  so 8 GB GPUs work.
- Runtime equals that of the DiffuEraser backbone, since the architecture and the number of steps are the
  same.

## 🧠 How it works

At inference, a propagation prior (ProPainter) gives a first fill inside the mask, and a video diffusion
model (BrushNet conditioning branch + UNet with temporal attention) refines it in 6 denoising steps over
22-frame windows; the fill is then feathered into the frames at full resolution.

What is new is the post-training of the diffusion model. Preference pairs need no human annotation and no
reward model: the clean video is the preferred sample, and a model rollout of intermediate difficulty,
composited so that the two differ only inside the mask, is the rejected one. A region-aware, winner-safe
objective weighs the error inside the mask, on its boundary and in the visible context, and keeps the
preferred sample from degrading. See the paper for details.

## 💡 Tips

- Long or high-resolution videos: lower `--max-size` (e.g. 640) to save memory and time; the output is
  still written at the input resolution.
- If a thin outline or a shadow of a removed object remains, increase `--dilation` or include the shadow in
  the mask.
- The fill is sharpest where the hidden background appears in other frames, for example when the camera
  or the object moves. Background that stays hidden for the whole clip, water or foliage that changes from
  frame to frame, and small objects such as signs or people inside the mask come out softer.
- Click tracking can lose thin, fast-moving parts. Check the tracked-mask preview; add clicks or upload a
  mask if something is missing.
- A fixed `--seed` reproduces a result up to tiny GPU floating-point differences.

## 📄 License

The PVI-DPO code and weights are released under the [Apache License 2.0](LICENSE). The inference pipeline
also uses third-party components under their own licenses, listed in [THIRD_PARTY.md](THIRD_PARTY.md). In
particular, the ProPainter prior is licensed under the [NTU S-Lab License 1.0](pvi_dpo/propainter/LICENSE)
and may be used for **non-commercial purposes only**.

## 📚 Citation

```bibtex
@inproceedings{huang2027pvidpo,
  title     = {{PVI-DPO}: Perceptual Video Inpainting via Informative-Safe Preference Mining
               and Region-Aware Direct Preference Optimization},
  author    = {Huang, Jia and Zhou, Hongyou and Huang, Qi and Liu, Hongbin and Sun, Zhengqi and Xu, Lumin},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## 🙏 Acknowledgements

PVI-DPO builds on [DiffuEraser](https://github.com/lixiaowen-xw/DiffuEraser),
[ProPainter](https://github.com/sczhou/ProPainter), [BrushNet](https://github.com/TencentARC/BrushNet),
[AnimateDiff](https://github.com/guoyww/AnimateDiff), [Diffusers](https://github.com/huggingface/diffusers)
and [SAM 2](https://github.com/facebookresearch/sam2). All videos shown here and in `examples/` are
sequences of [DAVIS 2017](https://davischallenge.org/) (CC BY 4.0). We thank all authors for releasing
their work.
