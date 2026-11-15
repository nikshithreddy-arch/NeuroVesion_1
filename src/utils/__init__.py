"""Utility package for NeuroVision (lazy imports: config/logging work without torch)."""

from src.utils.config import load_config
from src.utils.logging import get_logger


def __getattr__(name):
    if name == "set_seed":
        from src.utils.seed import set_seed
        return set_seed
    raise AttributeError(f"module 'src.utils' has no attribute '{name}'")


__all__ = ["load_config", "get_logger", "set_seed"]
