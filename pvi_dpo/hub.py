"""Locate or download every checkpoint PVI-DPO needs.

Nothing is bundled with the code. On first use the files below are fetched into the
Hugging Face cache (or into ``weights_dir`` if you pass one):

* PVI-DPO (BrushNet branch + motion UNet)  -> ``JiaHuang01/PVI-DPO``
* Stable Diffusion 1.5 text encoder, tokenizer and scheduler config
                                           -> ``stable-diffusion-v1-5/stable-diffusion-v1-5``
* VAE                                      -> ``stabilityai/sd-vae-ft-mse``
* ProPainter prior (RAFT, flow completion, ProPainter)
                                           -> GitHub release of sczhou/ProPainter
"""

from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from huggingface_hub import snapshot_download

PVI_DPO_REPO = os.environ.get("PVI_DPO_REPO", "JiaHuang01/PVI-DPO")
SD15_REPO = "stable-diffusion-v1-5/stable-diffusion-v1-5"
VAE_REPO = "stabilityai/sd-vae-ft-mse"
PROPAINTER_URL = "https://github.com/sczhou/ProPainter/releases/download/v0.1.0/"
PROPAINTER_FILES = ("raft-things.pth", "recurrent_flow_completion.pth", "ProPainter.pth")

SD15_PATTERNS = [
    "scheduler/scheduler_config.json",
    "tokenizer/*",
    "text_encoder/config.json",
    "text_encoder/model.fp16.safetensors",
]


@dataclass
class WeightPaths:
    pvi_dpo: str
    base_model: str
    vae: str
    propainter: str


def _is_complete(folder: Path, required) -> bool:
    return all((folder / r).exists() for r in required)


def _snapshot(repo_id: str, local_dir: Optional[Path], allow_patterns=None, revision=None) -> str:
    kwargs = dict(repo_id=repo_id, allow_patterns=allow_patterns, revision=revision)
    if local_dir is not None:
        kwargs["local_dir"] = str(local_dir)
    return snapshot_download(**kwargs)


def _download_propainter(folder: Path) -> str:
    folder.mkdir(parents=True, exist_ok=True)
    for name in PROPAINTER_FILES:
        target = folder / name
        if target.exists() and target.stat().st_size > 0:
            continue
        # One temporary file per process, so that several first runs started at once do not collide.
        tmp = folder / f"{name}.{os.getpid()}.part"
        print(f"[PVI-DPO] downloading {name} from the ProPainter release ...")
        try:
            urllib.request.urlretrieve(PROPAINTER_URL + name, tmp)
            os.replace(tmp, target)  # atomic; if another process finished first, its identical file is replaced
        finally:
            if tmp.exists():
                tmp.unlink()
    return str(folder)


def resolve_weights(weights_dir: Optional[str] = None, pvi_dpo: Optional[str] = None,
                    revision: Optional[str] = None) -> WeightPaths:
    """Return local paths of all checkpoints, downloading what is missing.

    ``weights_dir``: optional folder that holds (or will hold) ``pvi-dpo/``,
    ``stable-diffusion-v1-5/``, ``sd-vae-ft-mse/`` and ``propainter/``. Without it the
    Hugging Face cache is used and ProPainter goes to ``~/.cache/pvi_dpo/propainter``.
    ``pvi_dpo``: a local folder or a Hub repo id that overrides the PVI-DPO weights.
    """
    root = Path(weights_dir).expanduser() if weights_dir else None

    def sub(name):
        return root / name if root else None

    # PVI-DPO weights
    if pvi_dpo and Path(pvi_dpo).expanduser().is_dir():
        pvi_path = str(Path(pvi_dpo).expanduser())
    elif root and _is_complete(sub("pvi-dpo"), ["brushnet/config.json", "unet_main/config.json"]):
        pvi_path = str(sub("pvi-dpo"))
    else:
        pvi_path = _snapshot(pvi_dpo or PVI_DPO_REPO, sub("pvi-dpo"),
                             ["brushnet/*", "unet_main/*"], revision)

    # Stable Diffusion 1.5 components (text encoder / tokenizer / scheduler only)
    if root and _is_complete(sub("stable-diffusion-v1-5"), ["scheduler/scheduler_config.json", "tokenizer/vocab.json"]):
        base_path = str(sub("stable-diffusion-v1-5"))
    else:
        base_path = _snapshot(SD15_REPO, sub("stable-diffusion-v1-5"), SD15_PATTERNS)

    # VAE
    if root and _is_complete(sub("sd-vae-ft-mse"), ["config.json"]):
        vae_path = str(sub("sd-vae-ft-mse"))
    else:
        vae_path = _snapshot(VAE_REPO, sub("sd-vae-ft-mse"),
                             ["config.json", "diffusion_pytorch_model.safetensors"])

    # ProPainter
    pp_dir = sub("propainter") or Path(os.environ.get("PVI_DPO_CACHE", "~/.cache/pvi_dpo")).expanduser() / "propainter"
    pp_path = _download_propainter(Path(pp_dir))

    return WeightPaths(pvi_dpo=pvi_path, base_model=base_path, vae=vae_path, propainter=pp_path)
