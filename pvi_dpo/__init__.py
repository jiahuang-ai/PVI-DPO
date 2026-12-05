"""PVI-DPO: Perceptual Video Inpainting via Informative-Safe Preference Mining and
Region-Aware Direct Preference Optimization (AAAI 2027)."""

__version__ = "1.0.0"

from .pipeline import InpaintingResult, PVIDPOPipeline  # noqa: E402,F401

__all__ = ["PVIDPOPipeline", "InpaintingResult", "__version__"]
