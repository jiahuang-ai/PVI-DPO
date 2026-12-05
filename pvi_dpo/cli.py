"""Command line interface: ``pvi-dpo -i video.mp4 -m mask.mp4 -o result.mp4``."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pvi-dpo",
        description="PVI-DPO: remove objects or restore masked regions in videos.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("-i", "--video", help="input video file or folder of frames")
    p.add_argument("-m", "--mask", help="mask video, folder of masks, or one mask image for a static region")
    p.add_argument("-o", "--output", default="results/result.mp4", help="output video path")
    p.add_argument("--steps", type=int, default=6, help="denoising steps")
    p.add_argument("--seed", type=int, default=42, help="random seed (-1 for random)")
    p.add_argument("--dilation", type=int, default=4, help="grow the mask by N pixels")
    p.add_argument("--max-size", type=int, default=960, help="longest side used for processing")
    p.add_argument("--max-frames", type=int, default=None, help="only process the first N frames")
    p.add_argument("--fps", type=float, default=None, help="frame rate for frame-folder input")
    p.add_argument("--no-blend", action="store_true", help="hard mask edges instead of feathered compositing")
    p.add_argument("--processing-resolution", action="store_true",
                   help="output at processing resolution instead of pasting back into the full-resolution input")
    p.add_argument("--comparison", action="store_true", help="also save an input|result side-by-side video")
    p.add_argument("--save-frames", action="store_true", help="also save PNG frames next to the video")
    p.add_argument("--save-prior", action="store_true", help="also save the ProPainter prior")
    p.add_argument("--ref-stride", type=int, default=10, help="ProPainter prior: reference frame stride")
    p.add_argument("--neighbor-length", type=int, default=10, help="ProPainter prior: local window")
    p.add_argument("--subvideo-length", type=int, default=50, help="ProPainter prior: sub-video length")
    p.add_argument("--weights", default=None, help="PVI-DPO weights: Hub repo id or local folder")
    p.add_argument("--weights-dir", default=os.environ.get("PVI_DPO_WEIGHTS"),
                   help="keep all checkpoints in this folder (default: Hugging Face cache)")
    p.add_argument("--device", default=None, help="cuda, cuda:1 or cpu (CPU is very slow)")
    p.add_argument("--no-offload", action="store_true",
                   help="keep all models on the GPU (a few seconds faster, needs ~5 GB more GPU memory)")
    p.add_argument("--download-only", action="store_true", help="download all checkpoints and exit")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)

    if args.download_only:
        from .hub import resolve_weights

        paths = resolve_weights(args.weights_dir, args.weights)
        for k, v in vars(paths).items():
            print(f"{k:12s} {v}")
        return 0

    if not args.video or not args.mask:
        build_parser().print_help()
        print("\nerror: --video and --mask are required", file=sys.stderr)
        return 2

    from .io import write_frames, write_video
    from .pipeline import PVIDPOPipeline

    pipe = PVIDPOPipeline.from_pretrained(pvi_dpo=args.weights, weights_dir=args.weights_dir, device=args.device,
                                          offload=not args.no_offload)
    result = pipe(
        args.video, args.mask,
        num_inference_steps=args.steps,
        seed=None if args.seed is not None and args.seed < 0 else args.seed,
        mask_dilation=args.dilation, max_size=args.max_size, max_frames=args.max_frames, fps=args.fps,
        blend=not args.no_blend, keep_resolution=not args.processing_resolution,
        ref_stride=args.ref_stride, neighbor_length=args.neighbor_length, subvideo_length=args.subvideo_length,
        return_prior=args.save_prior,
    )

    out = Path(args.output)
    result.save(str(out))
    print(f"[PVI-DPO] result      -> {out}")
    stem = out.with_suffix("")
    if args.comparison:
        path = result.save_comparison(f"{stem}_comparison.mp4")
        print(f"[PVI-DPO] comparison  -> {path}")
    if args.save_frames:
        print(f"[PVI-DPO] frames      -> {write_frames(f'{stem}_frames', result.frames)}")
    if args.save_prior and result.prior is not None:
        print(f"[PVI-DPO] prior       -> {write_video(f'{stem}_prior.mp4', result.prior, result.fps)}")
    t = result.timings
    pw, ph = result.processing_size
    print(f"[PVI-DPO] {len(result.frames)} frames processed at {pw}x{ph}: prior {t['prior']:.1f}s, "
          f"diffusion {t['diffusion']:.1f}s, total {t['total']:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
