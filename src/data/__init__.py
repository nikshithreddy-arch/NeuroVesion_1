"""NeuroVision data package.

Imports are lazy so NumPy-only pieces (e.g. ``src.data.mvnn``) work without torch / MNE.
"""

from importlib import import_module
from typing import Any

_LAZY = {
    "ThingsEEGDataset": "src.data.eeg_dataset",
    "RepeatAveragingDataset": "src.data.eeg_dataset",
    "parse_events_and_stimuli": "src.data.event_parser",
    "preprocess_raw": "src.data.preprocessing",
    "extract_epochs_from_events": "src.data.preprocessing",
    "fit_whitening": "src.data.mvnn",
    "fit_groups": "src.data.mvnn",
}

__all__ = list(_LAZY)


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        return getattr(import_module(_LAZY[name]), name)
    raise AttributeError(f"module 'src.data' has no attribute '{name}'")
