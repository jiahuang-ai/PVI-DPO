"""Reading and writing videos, frame folders and masks."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Union

import cv2
import numpy as np
from PIL import Image

VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".gif")
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")

FrameLike = Union[np.ndarray, Image.Image]
VideoInput = Union[str, os.PathLike, Sequence[FrameLike]]


@dataclass
class Video:
    """RGB frames (uint8, HxWx3) plus the frame rate they were read at."""

    frames: List[np.ndarray]
    fps: float
    source: Optional[str] = None

    @property
    def size(self):  # (width, height)
        h, w = self.frames[0].shape[:2]
        return w, h

    def __len__(self):
        return len(self.frames)


def _sorted_images(folder: Path) -> List[Path]:
    files = [p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS]
    if not files:
        raise FileNotFoundError(f"No image files found in {folder}")
    return sorted(files)


def _to_rgb_array(frame: FrameLike) -> np.ndarray:
    if isinstance(frame, Image.Image):
        frame = np.asarray(frame.convert("RGB"))
    frame = np.asarray(frame)
    if frame.ndim == 2:
        frame = np.repeat(frame[..., None], 3, axis=2)
    if frame.shape[2] == 4:
        frame = frame[..., :3]
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(frame)


def read_video(source: VideoInput, max_frames: Optional[int] = None, fps: Optional[float] = None) -> Video:
    """Read a video file, a folder of frames, or a list of frames as RGB uint8 arrays."""
    if not isinstance(source, (str, os.PathLike)):
        frames = [_to_rgb_array(f) for f in source]
        if max_frames:
            frames = frames[:max_frames]
        return Video(frames, float(fps or 24.0))

    path = Path(source)
    if path.is_dir():
        frames = []
        for p in _sorted_images(path):
            frames.append(_to_rgb_array(Image.open(p)))
            if max_frames and len(frames) >= max_frames:
                break
        return Video(frames, float(fps or 24.0), str(path))

    if not path.exists():
        raise FileNotFoundError(path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video {path}")
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if max_frames and len(frames) >= max_frames:
            break
    cap.release()
    if not frames:
        raise IOError(f"No frames decoded from {path}")
    return Video(frames, float(fps or video_fps), str(path))


def read_masks(source: VideoInput, num_frames: int, size) -> List[np.ndarray]:
    """Read masks as binary uint8 arrays (1 = region to remove), one per frame.

    ``source`` may be a mask video, a folder of mask images, a single image (used for
    every frame), or a list of arrays. Any non-zero pixel is treated as masked.
    A shorter mask sequence is padded with its last mask.
    """
    w, h = size
    if isinstance(source, (str, os.PathLike)) and Path(source).is_file() and Path(source).suffix.lower() in IMAGE_EXTS:
        raw = [np.asarray(Image.open(source).convert("L"))]
    elif isinstance(source, (str, os.PathLike)):
        raw = [np.asarray(Image.fromarray(f).convert("L")) for f in read_video(source, max_frames=num_frames).frames]
    else:
        raw = []
        for m in source:
            m = np.asarray(m.convert("L") if isinstance(m, Image.Image) else m)
            if m.ndim == 3:
                m = m.max(axis=2)
            raw.append(m)
    if not raw:
        raise ValueError("Empty mask input")

    masks = []
    for m in raw[:num_frames]:
        if m.shape[:2] != (h, w):
            m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        masks.append((m > 127 if m.max() > 1 else m > 0).astype(np.uint8))
    while len(masks) < num_frames:
        masks.append(masks[-1].copy())
    return masks


def _ffmpeg_exe() -> Optional[str]:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def write_video(path: Union[str, os.PathLike], frames: Sequence[np.ndarray], fps: float,
                audio_from: Optional[str] = None, crf: int = 17) -> str:
    """Write RGB frames to an H.264 MP4 that plays in browsers; copies audio if available."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = [_to_rgb_array(f) for f in frames]
    h, w = frames[0].shape[:2]
    ffmpeg = _ffmpeg_exe()
    if ffmpeg is None:  # fallback without ffmpeg
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for f in frames:
            writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        writer.release()
        return str(path)

    tmp = Path(tempfile.mkdtemp()) / "video.mp4"
    pad_w, pad_h = w + (w % 2), h + (h % 2)  # yuv420p needs even sizes
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", f"{fps}", "-i", "-",
           "-vf", f"pad={pad_w}:{pad_h}", "-c:v", "libx264", "-preset", "medium",
           "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed to encode the video")

    if audio_from and Path(audio_from).is_file() and Path(audio_from).suffix.lower() in VIDEO_EXTS:
        muxed = tmp.with_name("muxed.mp4")
        duration = len(frames) / fps
        r = subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(tmp), "-i", str(audio_from),
                            "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy", "-c:a", "aac",
                            "-t", f"{duration:.3f}", str(muxed)])
        if r.returncode == 0 and muxed.exists():
            tmp = muxed
    shutil.move(str(tmp), str(path))
    shutil.rmtree(tmp.parent, ignore_errors=True)
    return str(path)


def write_frames(folder: Union[str, os.PathLike], frames: Sequence[np.ndarray]) -> str:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(frames):
        Image.fromarray(_to_rgb_array(f)).save(folder / f"{i:05d}.png")
    return str(folder)


def overlay_mask(frame: np.ndarray, mask: np.ndarray, color=(255, 64, 96), alpha=0.5) -> np.ndarray:
    """Tint the masked region and outline it, for previews."""
    out = frame.astype(np.float32).copy()
    m = mask.astype(bool)
    out[m] = out[m] * (1 - alpha) + np.array(color, np.float32) * alpha
    out = out.astype(np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, color, 2)
    return out


def side_by_side(*videos: Sequence[np.ndarray], labels: Optional[Sequence[str]] = None,
                 gap: int = 8) -> List[np.ndarray]:
    """Stack several frame lists horizontally, with optional captions."""
    n = min(len(v) for v in videos)
    out = []
    for i in range(n):
        tiles = []
        for j, v in enumerate(videos):
            tile = _to_rgb_array(v[i]).copy()
            if labels:
                _caption(tile, labels[j])
            tiles.append(tile)
            if j < len(videos) - 1:
                tiles.append(np.full((tile.shape[0], gap, 3), 255, np.uint8))
        out.append(np.concatenate(tiles, axis=1))
    return out


def _caption(img: np.ndarray, text: str):
    scale = max(0.5, img.shape[1] / 900)
    thick = max(1, int(round(scale * 2)))
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    pad = int(8 * scale)
    cv2.rectangle(img, (0, 0), (tw + 2 * pad, th + base + 2 * pad), (0, 0, 0), -1)
    cv2.putText(img, text, (pad, th + pad), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)
