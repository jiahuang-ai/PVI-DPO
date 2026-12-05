"""PVI-DPO web demo.

    python app.py                      # http://localhost:7860
    python app.py --share              # public Gradio link
    python app.py --weights-dir ./weights --port 8080

Three ways to give the region to fill:
  * Click the object (needs SAM 2: ``pip install -e ".[sam]"``); it is tracked through the video.
  * Brush over a fixed region on the first frame (logos, watermarks, timestamps, subtitles).
  * Upload a mask video, a folder-style mask image, or a single mask image.
"""

from __future__ import annotations

import argparse
import os
import warnings
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch

try:
    import gradio as gr
except ImportError as e:  # pragma: no cover
    raise SystemExit('The web demo needs Gradio: pip install -e ".[app]"') from e

from pvi_dpo import PVIDPOPipeline, __version__
from pvi_dpo.io import overlay_mask, read_masks, read_video, side_by_side, write_video
from pvi_dpo.pipeline import _processing_size

warnings.filterwarnings("ignore", category=DeprecationWarning, module="gradio")
warnings.filterwarnings("ignore", message=r".*parameter in the Blocks constructor will be removed.*")

ROOT = Path(__file__).resolve().parent
EXAMPLES = ROOT / "examples"
OUT_DIR = Path(tempfile.gettempdir()) / "pvi_dpo_demo"
EXAMPLE_LABELS = [("restore", "🧩 Restore missing regions"),
                  ("remove", "🎾 Remove a tennis player (zero-shot)"),
                  ("overlay", "⏱️ Remove a timestamp and logo (one mask image)")]

try:
    from sam2.build_sam import build_sam2_video_predictor_hf  # noqa: F401

    HAS_SAM2 = True
except ImportError:
    HAS_SAM2 = False

ARGS = None
_PIPE = None
_TRACKER = None
_LOCK = threading.Lock()


def get_pipe() -> PVIDPOPipeline:
    global _PIPE
    if _PIPE is None:
        _PIPE = PVIDPOPipeline.from_pretrained(pvi_dpo=ARGS.weights, weights_dir=ARGS.weights_dir, device=ARGS.device)
    return _PIPE


# ---------------------------------------------------------------------------- SAM 2 tracking
class Tracker:
    """Click-to-select with SAM 2: points on the first frame -> masks for every frame."""

    def __init__(self, model_id: str, device: str):
        from sam2.build_sam import build_sam2_video_predictor_hf

        self.device = device
        self.predictor = build_sam2_video_predictor_hf(model_id, device=device)
        self.state = None
        self.key = None

    def _autocast(self):
        if self.device.startswith("cuda"):
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return torch.autocast("cpu", enabled=False)

    def _state(self, frames_dir: str):
        if self.key != frames_dir:
            self.state = None
            torch.cuda.empty_cache()
            with torch.inference_mode(), self._autocast():
                self.state = self.predictor.init_state(video_path=frames_dir, offload_video_to_cpu=True)
            self.key = frames_dir
        return self.state

    def preview(self, frames_dir: str, points, labels) -> np.ndarray:
        state = self._state(frames_dir)
        with torch.inference_mode(), self._autocast():
            self.predictor.reset_state(state)
            _, _, logits = self.predictor.add_new_points_or_box(
                state, frame_idx=0, obj_id=1, points=np.array(points, np.float32),
                labels=np.array(labels, np.int32))
        return (logits[0, 0] > 0).cpu().numpy().astype(np.uint8)

    def track(self, frames_dir: str, points, labels, n: int, progress=None):
        state = self._state(frames_dir)
        masks = [None] * n
        with torch.inference_mode(), self._autocast():
            self.predictor.reset_state(state)
            self.predictor.add_new_points_or_box(
                state, frame_idx=0, obj_id=1, points=np.array(points, np.float32),
                labels=np.array(labels, np.int32))
            for k, (idx, _, logits) in enumerate(self.predictor.propagate_in_video(state)):
                masks[idx] = (logits[0, 0] > 0).cpu().numpy().astype(np.uint8)
                if progress is not None:
                    progress((k + 1) / n, desc="Tracking")
        return [m if m is not None else np.zeros_like(masks[0]) for m in masks]

    def release(self):
        self.state, self.key = None, None
        torch.cuda.empty_cache()


def get_tracker() -> Tracker:
    global _TRACKER
    if _TRACKER is None:
        dev = ARGS.device or ("cuda" if torch.cuda.is_available() else "cpu")
        _TRACKER = Tracker(ARGS.sam_model, dev)
    return _TRACKER


# ---------------------------------------------------------------------------- helpers
def _session_dir() -> Path:
    d = OUT_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}-{os.urandom(3).hex()}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _draw_points(img: np.ndarray, points, labels, mask=None) -> np.ndarray:
    out = overlay_mask(img, mask) if mask is not None and mask.any() else img.copy()
    r = max(5, img.shape[1] // 120)
    for (x, y), lab in zip(points, labels):
        color = (64, 220, 120) if lab == 1 else (255, 72, 72)
        cv2.circle(out, (int(x), int(y)), r + 2, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(out, (int(x), int(y)), r, color, -1, cv2.LINE_AA)
    return out


def _editor_mask(value, shape) -> np.ndarray | None:
    """Union of everything painted in the ImageEditor."""
    if not value:
        return None
    layers = value.get("layers") or []
    mask = np.zeros(shape[:2], np.uint8)
    for layer in layers:
        if layer is None:
            continue
        a = layer[..., 3] if layer.ndim == 3 and layer.shape[2] == 4 else layer.max(axis=2) if layer.ndim == 3 else layer
        if a.shape[:2] != mask.shape:
            a = cv2.resize(a, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_NEAREST)
        mask |= (a > 0).astype(np.uint8)
    return mask if mask.any() else None


# ---------------------------------------------------------------------------- callbacks
def on_video(video_path, max_size):
    """New input video: extract frames for tracking and reset every mask editor."""
    empty = dict(frames_dir=None, n=0, fps=0, points=[], labels=[], masks=None, first=None)
    if not video_path:
        return empty, None, None, None, "", "upload"
    vid = read_video(video_path)
    ow, oh = vid.size
    pw, ph = _processing_size(ow, oh, int(max_size))
    session = _session_dir()
    frames_dir = session / "frames"
    frames_dir.mkdir()
    if HAS_SAM2:  # SAM 2 reads a folder of JPEGs
        for i, f in enumerate(vid.frames):
            small = cv2.resize(f, (pw, ph), interpolation=cv2.INTER_AREA) if (pw, ph) != (ow, oh) else f
            cv2.imwrite(str(frames_dir / f"{i:05d}.jpg"), cv2.cvtColor(small, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
    first = vid.frames[0]
    first_small = cv2.resize(first, (pw, ph), interpolation=cv2.INTER_AREA) if (pw, ph) != (ow, oh) else first
    state = dict(frames_dir=str(frames_dir), n=len(vid), fps=vid.fps, points=[], labels=[], masks=None,
                 first=first_small, session=str(session))
    info = f"**{ow}×{oh}** · {len(vid)} frames · {vid.fps:.2f} fps · {len(vid) / vid.fps:.1f} s"
    editor = {"background": first, "layers": [], "composite": first}
    return state, first_small, editor, None, info, gr.skip()


def on_click(state, polarity, evt: gr.SelectData):
    if not state or state.get("first") is None:
        raise gr.Error("Upload a video first.")
    x, y = evt.index
    state["points"].append([float(x), float(y)])
    state["labels"].append(1 if polarity.startswith("Add") else 0)
    mask = get_tracker().preview(state["frames_dir"], state["points"], state["labels"])
    state["masks"] = None
    return state, _draw_points(state["first"], state["points"], state["labels"], mask), "click"


def on_undo(state):
    if not state or not state.get("points"):
        return state, state.get("first") if state else None
    state["points"].pop()
    state["labels"].pop()
    state["masks"] = None
    mask = get_tracker().preview(state["frames_dir"], state["points"], state["labels"]) if state["points"] else None
    return state, _draw_points(state["first"], state["points"], state["labels"], mask)


def on_clear(state):
    if not state:
        return state, None, None
    state["points"], state["labels"], state["masks"] = [], [], None
    return state, state.get("first"), None


def on_track(state, progress=gr.Progress()):
    if not state or not state.get("points"):
        raise gr.Error("Click on the object first.")
    tracker = get_tracker()
    masks = tracker.track(state["frames_dir"], state["points"], state["labels"], state["n"], progress)
    state["masks"] = masks
    frames = read_video(state["frames_dir"]).frames
    preview = [overlay_mask(f, m) for f, m in zip(frames, masks)]
    path = write_video(Path(state["session"]) / "tracked_mask.mp4", preview, state["fps"], crf=23)
    return state, path, "click"


def run(video_path, mode, state, editor_value, mask_file, steps, seed, dilation, max_size, max_frames, blend,
        progress=gr.Progress(track_tqdm=True)):
    if not video_path:
        raise gr.Error("Upload a video first.")
    if mode == "click":
        if not state or state.get("masks") is None:
            raise gr.Error("Click the object and press “Track through video” first.")
        mask = state["masks"]
    elif mode == "draw":
        mask = _editor_mask(editor_value, read_video(video_path, max_frames=1).frames[0].shape)
        if mask is None:
            raise gr.Error("Brush over the region to fill on the first frame.")
        mask = [mask]
    else:
        if mask_file is None:
            raise gr.Error("Upload a mask video or image, or use one of the other mask tabs.")
        mask = mask_file if isinstance(mask_file, str) else mask_file.name

    with _LOCK:
        pipe = get_pipe()
        if _TRACKER is not None:
            _TRACKER.release()
        try:
            result = pipe(video_path, mask, num_inference_steps=int(steps), seed=int(seed) if seed >= 0 else None,
                          mask_dilation=int(dilation), max_size=int(max_size),
                          max_frames=int(max_frames) if max_frames else None, blend=bool(blend), progress=True)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            raise gr.Error("Out of GPU memory even at 512 px. Set “Max frames” to process a shorter clip.")

    session = Path(state["session"]) if state and state.get("session") else _session_dir()
    stem = Path(video_path).stem
    out_path = result.save(str(session / f"{stem}_pvi-dpo.mp4"))
    shown = [overlay_mask(f, m) for f, m in zip(result.inputs, result.masks)]
    cmp_path = write_video(session / f"{stem}_comparison.mp4",
                           side_by_side(shown, result.frames, labels=["Input + mask", "PVI-DPO"]), result.fps)
    t = result.timings
    h, w = result.frames[0].shape[:2]
    pw, ph = result.processing_size
    stats = (f"✅ **{len(result.frames)} frames** at {w}×{h} (processed at {pw}×{ph}) in **{t['total']:.1f} s** "
             f"(prior {t['prior']:.1f} s · diffusion {t['diffusion']:.1f} s)")
    return out_path, cmp_path, stats


# ---------------------------------------------------------------------------- layout
CSS = """
#hero {text-align:center; padding: 10px 0 2px 0}
#hero h1 {font-size: 2.6em; font-weight: 700; letter-spacing: -1px; margin-bottom: 0;
          background: linear-gradient(100deg,#7c6cff,#3dd6f5); -webkit-background-clip: text; color: transparent}
#hero h3 {font-weight: 500; margin-top: 4px; opacity: .85}
#hero .links a {margin: 0 8px; text-decoration: none; font-weight: 600}
#run-btn {font-size: 1.15em; min-height: 52px; border: 0;
          background: linear-gradient(100deg,#7c6cff,#3dd6f5); color: #0a0c14}
footer {visibility: hidden}
"""

HERO = f"""
<div id="hero">
  <h1>PVI-DPO</h1>
  <h3>Restore missing regions · remove objects · clean overlays · AAAI 2027</h3>
  <div class="links">
    <a href="https://jiahuang-ai.github.io/PVI-DPO/" target="_blank">🌐 Project page</a>
    <a href="https://github.com/jiahuang-ai/PVI-DPO" target="_blank">💻 GitHub</a>
    <a href="https://huggingface.co/JiaHuang01/PVI-DPO" target="_blank">🤗 Model</a>
    <span style="opacity:.6">v{__version__}</span>
  </div>
</div>
"""

HOWTO = """
**1.** Upload a video. **2.** Mark the region to fill: click an object, brush a fixed region, or upload a mask.
**3.** Press **Inpaint**. The result keeps the original resolution, frame rate and audio.
"""

FOOTER = """
<div style="text-align:center; opacity:.7; font-size:.9em; margin-top:12px">
PVI-DPO code and weights: Apache-2.0. The ProPainter prior used at inference is under the NTU S-Lab
License 1.0 (non-commercial use only).
</div>
"""


def build_ui():
    theme = gr.themes.Soft(primary_hue="violet", secondary_hue="cyan",
                           font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "sans-serif"])
    with gr.Blocks(title="PVI-DPO · Video Inpainting", theme=theme, css=CSS) as demo:
        gr.HTML(HERO)
        gr.Markdown(HOWTO)
        state = gr.State(None)
        mode = gr.State("upload")

        with gr.Row(equal_height=False):
            with gr.Column(scale=1):
                video = gr.Video(label="① Input video", sources=["upload"], height=320, elem_id="input-video")
                info = gr.Markdown("")

                gr.Markdown("#### ② Region to fill")
                with gr.Tabs(selected="upload") as tabs:
                    with gr.Tab("🖱️ Click object", id="click") as tab_click:
                        if HAS_SAM2:
                            gr.Markdown("Click the object on the first frame. One click may select only a part "
                                        "(e.g. a shirt): add clicks until the whole object is covered, and use "
                                        "*Remove* clicks to exclude background. Then press **Track through video**.")
                            polarity = gr.Radio(["Add (object)", "Remove (background)"], value="Add (object)",
                                                show_label=False)
                            click_img = gr.Image(label="Click on the first frame", type="numpy",
                                                 interactive=False, height=320, elem_id="click-img")
                            with gr.Row():
                                undo_btn = gr.Button("↶ Undo", size="sm")
                                clear_btn = gr.Button("✕ Clear", size="sm")
                                track_btn = gr.Button("Track through video ▶", size="sm", variant="secondary", elem_id="track-btn")
                            tracked = gr.Video(label="Tracked mask", height=240, interactive=False, elem_id="tracked-video")
                        else:
                            gr.Markdown("Click-to-select uses SAM 2, which is not installed.\n\n"
                                        '`pip install -e ".[sam]"` and restart the demo.')
                    with gr.Tab("🖌️ Brush region", id="draw") as tab_draw:
                        editor = gr.ImageEditor(
                            label="Paint over a fixed region (logo, watermark, timestamp, subtitles)",
                            type="numpy", sources=(), transforms=(), layers=False, height=360,
                            brush=gr.Brush(default_size=24, colors=["#ff5c7a"], color_mode="fixed"))
                    with gr.Tab("📁 Upload mask", id="upload") as tab_upload:
                        mask_file = gr.File(label="Mask video or image (white = region to fill)",
                                            file_types=[".mp4", ".mov", ".avi", ".mkv", ".webm", ".gif",
                                                        ".png", ".jpg", ".jpeg", ".bmp", ".webp"],
                                            type="filepath")

                with gr.Accordion("⚙️ Settings", open=False):
                    with gr.Row():
                        steps = gr.Slider(2, 20, value=6, step=1, label="Denoising steps")
                        seed = gr.Number(value=42, precision=0, label="Seed (-1 = random)")
                    with gr.Row():
                        dilation = gr.Slider(0, 24, value=4, step=1, label="Mask dilation (px)")
                        max_size = gr.Slider(384, 1280, value=960, step=64, label="Processing size (longest side)")
                    with gr.Row():
                        max_frames = gr.Number(value=0, precision=0, label="Max frames (0 = all)")
                        blend = gr.Checkbox(value=True, label="Feathered blending")

                run_btn = gr.Button("✨ Inpaint", variant="primary", elem_id="run-btn")

                examples = [(n, label) for n, label in EXAMPLE_LABELS if (EXAMPLES / n / "video.mp4").exists()]
                if examples:
                    gr.Examples([[str(EXAMPLES / n / "video.mp4"), str(next((EXAMPLES / n).glob("mask.*")))]
                                 for n, _ in examples],
                                inputs=[video, mask_file], example_labels=[lab for _, lab in examples],
                                label="Examples (video + mask)")

            with gr.Column(scale=1):
                result = gr.Video(label="③ Result", height=360, interactive=False, autoplay=True, loop=True,
                                  elem_id="result-video")
                comparison = gr.Video(label="Input | Result", height=240, interactive=False, autoplay=True,
                                      loop=True)
                stats = gr.Markdown("")

        gr.HTML(FOOTER)

        # events
        tab_click.select(lambda: "click", None, mode)
        tab_draw.select(lambda: "draw", None, mode)
        tab_upload.select(lambda: "upload", None, mode)
        click_out = click_img if HAS_SAM2 else gr.State(None)
        tracked_out = tracked if HAS_SAM2 else gr.State(None)
        video.change(on_video, [video, max_size], [state, click_out, editor, tracked_out, info, mode])
        mask_file.change(lambda f: ("upload", gr.Tabs(selected="upload")) if f else (gr.skip(), gr.skip()),
                         mask_file, [mode, tabs])
        if HAS_SAM2:
            click_img.select(on_click, [state, polarity], [state, click_img, mode])
            undo_btn.click(on_undo, state, [state, click_img])
            clear_btn.click(on_clear, state, [state, click_img, tracked])
            track_btn.click(on_track, state, [state, tracked, mode])
        run_btn.click(run, [video, mode, state, editor, mask_file, steps, seed, dilation, max_size, max_frames, blend],
                      [result, comparison, stats])
    return demo


def main():
    global ARGS
    p = argparse.ArgumentParser(description="PVI-DPO web demo")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="create a public Gradio link")
    p.add_argument("--weights", default=None, help="PVI-DPO weights: Hub repo id or local folder")
    p.add_argument("--weights-dir", default=os.environ.get("PVI_DPO_WEIGHTS"), help="folder for all checkpoints")
    p.add_argument("--sam-model", default="facebook/sam2.1-hiera-large", help="SAM 2 checkpoint on the Hub")
    p.add_argument("--device", default=None)
    p.add_argument("--preload", action="store_true", help="load the model before the first request")
    ARGS = p.parse_args()
    if ARGS.preload:
        get_pipe()
    demo = build_ui()
    demo.queue(max_size=8).launch(server_name=ARGS.host, server_port=ARGS.port, share=ARGS.share)


if __name__ == "__main__":
    main()
