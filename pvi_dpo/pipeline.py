# The denoising procedure follows DiffuEraser (https://github.com/lixiaowen-xw/DiffuEraser,
# Apache-2.0): ProPainter prior -> noised prior latents -> key-frame pre-inference ->
# windowed BrushNet + motion-UNet denoising -> soft compositing.
"""High-level PVI-DPO video inpainting pipeline."""

from __future__ import annotations

import gc
import time
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import cv2
import numpy as np
import scipy.ndimage
import torch
from einops import repeat
from PIL import Image

from .hub import WeightPaths, resolve_weights
from .io import VideoInput, overlay_mask, read_masks, read_video, side_by_side, write_video
from .prior import ProPainterPrior

WINDOW = 22  # frames denoised jointly by the motion UNet

# Harmless upstream deprecation notices that would otherwise flood the console.
warnings.filterwarnings("ignore", message=r".*`scale` is deprecated.*")
warnings.filterwarnings("ignore", message=r".*torch\.meshgrid: in an upcoming release.*")
warnings.filterwarnings("ignore", message=r".*torch\.cuda\.amp\.autocast\(args\.\.\.\)` is deprecated.*")


def _default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def _processing_size(w: int, h: int, max_size: int):
    if max(w, h) > max_size:
        r = max(w, h) / max_size
        w, h = int(w / r), int(h / r)
    return w - w % 8, h - h % 8


def _dilate(mask: np.ndarray, iterations: int) -> np.ndarray:
    if iterations <= 0:
        return (mask > 0).astype(np.uint8)
    return scipy.ndimage.binary_dilation(mask > 0, iterations=iterations).astype(np.uint8)


def _soft_mask(mask: np.ndarray, blur: int = 21) -> np.ndarray:
    """Mask feathered outward with a Gaussian, as in DiffuEraser's compositing (float, HxW)."""
    m = mask.astype(np.float32)
    blurred = cv2.GaussianBlur((m * 255).astype(np.uint8), (blur, blur), 0) / 255.0
    return 1.0 - (1.0 - m) * (1.0 - blurred)


@dataclass
class InpaintingResult:
    frames: List[np.ndarray]                 # inpainted RGB frames at the input resolution
    fps: float
    masks: List[np.ndarray]                  # binary masks actually used (after dilation)
    inputs: List[np.ndarray]                 # original RGB frames
    prior: Optional[List[np.ndarray]] = None  # ProPainter prior (processing resolution)
    timings: Dict[str, float] = field(default_factory=dict)
    source: Optional[str] = None
    processing_size: Optional[tuple] = None  # (width, height) the model ran at

    def save(self, path: str, keep_audio: bool = True) -> str:
        return write_video(path, self.frames, self.fps, audio_from=self.source if keep_audio else None)

    def save_comparison(self, path: str) -> str:
        h, w = self.frames[0].shape[:2]
        masks = [cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) for m in self.masks]
        shown = [overlay_mask(f, m) for f, m in zip(self.inputs, masks)]
        frames = side_by_side(shown, self.frames, labels=["Input + mask", "PVI-DPO"])
        return write_video(path, frames, self.fps)


class PVIDPOPipeline:
    """Perceptual video inpainting / object removal with PVI-DPO.

    >>> pipe = PVIDPOPipeline.from_pretrained()
    >>> result = pipe("video.mp4", "mask.mp4")
    >>> result.save("result.mp4")
    """

    def __init__(self, weights: WeightPaths, device: Optional[str] = None, dtype=torch.float16,
                 offload: bool = True):
        from diffusers import AutoencoderKL, PNDMScheduler, UniPCMultistepScheduler
        from diffusers.image_processor import VaeImageProcessor
        from diffusers.utils import logging as diffusers_logging
        from transformers import CLIPTextModel, CLIPTokenizer

        from .models.brushnet_CA import BrushNetModel
        from .models.pipeline_diffueraser import StableDiffusionDiffuEraserPipeline
        from .models.unet_motion_model import UNetMotionModel

        self.device = torch.device(device or _default_device())
        self.dtype = dtype if self.device.type != "cpu" else torch.float32
        self.weights = weights
        # Keep the diffusion models in CPU memory while the ProPainter prior runs. The two stages
        # never overlap, so this lowers peak GPU memory by ~5 GB without changing the result.
        self.offload = offload and self.device.type == "cuda"

        verbosity = diffusers_logging.get_verbosity()
        diffusers_logging.set_verbosity_error()  # silence "config attributes ... ignored" notices
        try:
            vae = AutoencoderKL.from_pretrained(weights.vae)
            tokenizer = CLIPTokenizer.from_pretrained(weights.base_model, subfolder="tokenizer")
            try:
                text_encoder = CLIPTextModel.from_pretrained(weights.base_model, subfolder="text_encoder",
                                                             variant="fp16")
            except (OSError, ValueError):
                text_encoder = CLIPTextModel.from_pretrained(weights.base_model, subfolder="text_encoder")
            brushnet = BrushNetModel.from_pretrained(weights.pvi_dpo, subfolder="brushnet")
            unet = UNetMotionModel.from_pretrained(weights.pvi_dpo, subfolder="unet_main")
            # Same scheduler construction as DiffuEraser: UniPC built from the SD-1.5 scheduler config.
            base_scheduler = PNDMScheduler.from_pretrained(weights.base_model, subfolder="scheduler")
        finally:
            diffusers_logging.set_verbosity(verbosity)
        scheduler = UniPCMultistepScheduler.from_config(base_scheduler.config)

        self.pipe = StableDiffusionDiffuEraserPipeline(
            vae=vae, text_encoder=text_encoder, tokenizer=tokenizer, unet=unet, brushnet=brushnet,
            scheduler=scheduler, safety_checker=None, feature_extractor=None, requires_safety_checker=False,
        ).to(dtype=self.dtype)
        self._move_diffusion("cpu" if self.offload else self.device)
        self.pipe.set_progress_bar_config(disable=True)
        self.noise_scheduler = UniPCMultistepScheduler.from_config(self.pipe.scheduler.config)
        self.vae = self.pipe.vae
        self.image_processor = VaeImageProcessor(vae_scale_factor=2 ** (len(vae.config.block_out_channels) - 1),
                                                 do_convert_rgb=True)
        self.prior_model = ProPainterPrior(weights.propainter, self.device)

    @classmethod
    def from_pretrained(cls, pvi_dpo: Optional[str] = None, weights_dir: Optional[str] = None,
                        device: Optional[str] = None, dtype=torch.float16, revision: Optional[str] = None,
                        offload: bool = True):
        """Download (once) and load all checkpoints.

        ``pvi_dpo``: Hub repo id or local folder of the PVI-DPO weights (default: ``JiaHuang01/PVI-DPO``).
        ``weights_dir``: keep every checkpoint in this folder instead of the Hugging Face cache.
        ``offload``: move the diffusion models to CPU memory while the prior runs (saves ~5 GB of
        GPU memory, costs a few seconds per video). Set ``False`` on large GPUs.
        """
        return cls(resolve_weights(weights_dir, pvi_dpo, revision), device=device, dtype=dtype, offload=offload)

    # ------------------------------------------------------------------ helpers
    def _move_diffusion(self, device):
        from diffusers.utils import logging as diffusers_logging

        verbosity = diffusers_logging.get_verbosity()
        diffusers_logging.set_verbosity_error()  # "fp16 on cpu" notice is irrelevant: nothing runs there
        try:
            self.pipe.to(device)
        finally:
            diffusers_logging.set_verbosity(verbosity)
        if torch.device(device).type == "cpu":
            torch.cuda.empty_cache()

    def _encode(self, images: List[Image.Image], width: int, height: int, generator) -> torch.Tensor:
        pixels = torch.cat([self.image_processor.preprocess(im, height=height, width=width).to(torch.float32)
                            for im in images]).to(self.device, self.dtype)
        latents = []
        with torch.no_grad():
            for i in range(0, pixels.shape[0], 4):
                latents.append(self.vae.encode(pixels[i:i + 4]).latent_dist.sample(generator=generator))
        return torch.cat(latents) * self.vae.config.scaling_factor

    def _decode(self, latents: torch.Tensor) -> List[Image.Image]:
        latents = latents / self.vae.config.scaling_factor
        with torch.no_grad():
            video = torch.cat([self.vae.decode(latents[t:t + 1].to(self.dtype)).sample for t in range(latents.shape[0])])
        return self.image_processor.postprocess(video.float(), output_type="pil")

    def _denoise(self, images, masks, latents, steps, generator):
        with torch.no_grad():
            return self.pipe(num_frames=WINDOW, prompt="", images=images, masks=masks, num_inference_steps=steps,
                             generator=generator, guidance_scale=0.0, latents=latents)

    # ------------------------------------------------------------------ main entry
    def __call__(self, video: VideoInput, mask: VideoInput, *, num_inference_steps: int = 6,
                 seed: Optional[int] = 42, mask_dilation: int = 4, max_size: int = 960,
                 max_frames: Optional[int] = None, fps: Optional[float] = None, blend: bool = True,
                 keep_resolution: bool = True, ref_stride: int = 10, neighbor_length: int = 10,
                 subvideo_length: int = 50, return_prior: bool = False, progress: bool = True,
                 auto_downscale: bool = True) -> InpaintingResult:
        """Inpaint ``video`` inside ``mask``.

        Args:
            video: video file, folder of frames, or list of RGB frames.
            mask: mask video, folder of mask images, a single mask image (static region),
                or list of arrays. Non-zero pixels are filled.
            num_inference_steps: denoising steps (PVI-DPO is evaluated with 6).
            seed: random seed; ``None`` for a different result every call.
            mask_dilation: grow the mask by this many pixels (at processing resolution).
            max_size: longest side used for processing; larger videos are downscaled.
            max_frames: process only the first ``max_frames`` frames.
            keep_resolution: paste the result back into the full-resolution input, so pixels
                outside the (feathered) mask stay untouched.
            ref_stride / neighbor_length / subvideo_length: ProPainter prior settings.
            auto_downscale: if the GPU runs out of memory, retry at a smaller processing size
                (768, 640, 512) instead of failing.
        """
        t0 = time.time()
        vid = read_video(video, max_frames=max_frames, fps=fps)
        sizes = [max_size] + ([s for s in (768, 640, 512) if s < max_size] if auto_downscale else [])
        for i, size in enumerate(sizes):
            try:
                return self._inpaint(vid, mask, t0, num_inference_steps=num_inference_steps, seed=seed,
                                     mask_dilation=mask_dilation, max_size=size, blend=blend,
                                     keep_resolution=keep_resolution, ref_stride=ref_stride,
                                     neighbor_length=neighbor_length, subvideo_length=subvideo_length,
                                     return_prior=return_prior, progress=progress)
            except torch.cuda.OutOfMemoryError:
                if i == len(sizes) - 1:
                    raise
            # outside the except block, so the failed attempt's tensors can be freed
            gc.collect()
            torch.cuda.empty_cache()
            print(f"[PVI-DPO] out of GPU memory at processing size {size}; retrying at {sizes[i + 1]} "
                  f"(the result is still written at the input resolution)")

    def _inpaint(self, vid, mask, t0, *, num_inference_steps, seed, mask_dilation, max_size, blend,
                 keep_resolution, ref_stride, neighbor_length, subvideo_length, return_prior, progress):
        timings = {}
        orig_frames = vid.frames
        n = len(orig_frames)
        ow, oh = vid.size
        if max(ow, oh) < 64:
            raise ValueError("Video is too small")
        pw, ph = _processing_size(ow, oh, max_size)

        orig_masks = read_masks(mask, n, (ow, oh))
        frames = [cv2.resize(f, (pw, ph), interpolation=cv2.INTER_AREA) if (pw, ph) != (ow, oh) else f
                  for f in orig_frames]
        masks = [_dilate(cv2.resize(m, (pw, ph), interpolation=cv2.INTER_NEAREST), mask_dilation)
                 for m in orig_masks]
        if not any(m.any() for m in masks):
            raise ValueError("The mask is empty: nothing to inpaint")
        timings["load"] = time.time() - t0

        # short clips are padded with their last frame (the model denoises 22-frame windows)
        n_pad = max(0, WINDOW + 1 - n)
        frames_p = frames + [frames[-1]] * n_pad
        masks_p = masks + [masks[-1]] * n_pad

        # 1) ProPainter prior
        t = time.time()
        if self.offload:
            self._move_diffusion("cpu")
        try:
            prior = self.prior_model(frames_p, masks_p, ref_stride=ref_stride, neighbor_length=neighbor_length,
                                     subvideo_length=subvideo_length, progress=progress)
        finally:
            gc.collect()
            torch.cuda.empty_cache()
            if self.offload:
                self._move_diffusion(self.device)
        timings["prior"] = time.time() - t

        # 2) PVI-DPO refinement
        t = time.time()
        generator = torch.Generator(device=self.device).manual_seed(seed) if seed is not None else None
        n_total = len(frames_p)
        n_clip = int(np.ceil(n_total / WINDOW))
        masks_pil = [Image.fromarray(m * 255) for m in masks_p]
        masked_pil = [Image.fromarray((f * (1 - m[..., None])).astype(np.uint8)) for f, m in zip(frames_p, masks_p)]
        prior_pil = [Image.fromarray(p) for p in prior]

        from diffusers.utils.torch_utils import randn_tensor

        noise_pre = randn_tensor((WINDOW, 4, ph // 8, pw // 8), generator=generator, device=self.device,
                                 dtype=self.pipe.text_encoder.dtype)
        noise = repeat(noise_pre, "t c h w -> (repeat t) c h w", repeat=n_clip)[:n_total]
        latents = self._encode(prior_pil, pw, ph, generator)
        timesteps = torch.tensor([0], device=self.device).long()

        if n_total > WINDOW * 2:  # key-frame pre-inference for long videos
            step = n_total / WINDOW
            idx = [int(i * step) for i in range(WINDOW)]
            noisy_pre = self.noise_scheduler.add_noise(torch.stack([latents[i] for i in idx]), noise_pre, timesteps)
            pre = self._denoise([masked_pil[i] for i in idx], [masks_pil[i] for i in idx], noisy_pre,
                                num_inference_steps, generator).latents
            torch.cuda.empty_cache()
            pre_images = self._decode(pre)
            black = Image.new("L", masks_pil[0].size, 0)
            for j, i in enumerate(idx):
                latents[i] = pre[j]
                masks_pil[i] = black
                masked_pil[i] = pre_images[j]
            gc.collect()
            torch.cuda.empty_cache()

        noisy = self.noise_scheduler.add_noise(latents, noise, timesteps)
        out = self._denoise(masked_pil, masks_pil, noisy, num_inference_steps, generator).frames
        out = [np.asarray(im.convert("RGB")) for im in out[:n]]
        timings["diffusion"] = time.time() - t
        gc.collect()
        torch.cuda.empty_cache()

        # 3) compositing
        t = time.time()
        results = []
        for i in range(n):
            soft = _soft_mask(masks[i]) if blend else masks[i].astype(np.float32)
            if keep_resolution and (pw, ph) != (ow, oh):
                gen = cv2.resize(out[i], (ow, oh), interpolation=cv2.INTER_CUBIC)
                soft = cv2.resize(soft, (ow, oh), interpolation=cv2.INTER_LINEAR)
                base = orig_frames[i]
            else:
                gen, base = out[i], frames[i]
            soft = soft[..., None]
            results.append((gen.astype(np.float32) * soft + base.astype(np.float32) * (1 - soft)).round().astype(np.uint8))
        timings["composite"] = time.time() - t
        timings["total"] = time.time() - t0

        keep_full = keep_resolution and (pw, ph) != (ow, oh)
        return InpaintingResult(
            frames=results, fps=vid.fps, masks=masks if not keep_full else
            [cv2.resize(m, (ow, oh), interpolation=cv2.INTER_NEAREST) for m in masks],
            inputs=orig_frames if keep_full else frames, prior=prior[:n] if return_prior else None,
            timings=timings, source=vid.source, processing_size=(pw, ph))
