# Third-party components

PVI-DPO's own code and weights are released under the [Apache License 2.0](LICENSE).
It builds on the components below; please also follow their licenses.

## Included in this repository

| Component | Location | License |
|---|---|---|
| [DiffuEraser](https://github.com/lixiaowen-xw/DiffuEraser) model and pipeline code (with parts of [BrushNet](https://github.com/TencentARC/BrushNet), [AnimateDiff](https://github.com/guoyww/AnimateDiff) and [Diffusers](https://github.com/huggingface/diffusers)) | `pvi_dpo/models/` | Apache-2.0 |
| [ProPainter](https://github.com/sczhou/ProPainter) inference code | `pvi_dpo/propainter/` | [NTU S-Lab License 1.0](pvi_dpo/propainter/LICENSE), **non-commercial use only** |
| [RAFT](https://github.com/princeton-vl/RAFT) optical flow | `pvi_dpo/propainter/RAFT/` | BSD 3-Clause |
| Example clips from the DiffuEraser repository (sources: [Pexels](https://www.pexels.com/), [DAVIS](https://davischallenge.org/)) | `examples/` | see the original sources |

## Downloaded at run time

| Checkpoint | Source | License |
|---|---|---|
| PVI-DPO (BrushNet branch + motion UNet) | [JiaHuang01/PVI-DPO](https://huggingface.co/JiaHuang01/PVI-DPO) | Apache-2.0 |
| Stable Diffusion 1.5 text encoder, tokenizer, scheduler config | [stable-diffusion-v1-5/stable-diffusion-v1-5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) | CreativeML OpenRAIL-M |
| VAE | [stabilityai/sd-vae-ft-mse](https://huggingface.co/stabilityai/sd-vae-ft-mse) | MIT |
| ProPainter, recurrent flow completion, RAFT weights | [ProPainter release v0.1.0](https://github.com/sczhou/ProPainter/releases/tag/v0.1.0) | NTU S-Lab License 1.0, **non-commercial use only** |
| SAM 2.1 (optional, web demo only) | [facebook/sam2.1-hiera-large](https://huggingface.co/facebook/sam2.1-hiera-large) | Apache-2.0 |

Because the ProPainter prior is part of the inference pipeline, commercial use of the
complete pipeline requires permission from the ProPainter authors.
