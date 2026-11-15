"""EEG architectures and projection heads for NeuroVision."""

from src.models.aligner import NeuroVisionModel, build_model
from src.models.eeg_conformer import EEGConformerEncoder, TemporalTransformer
from src.models.eeg_encoder import ENCODER_TYPES, build_eeg_encoder
from src.models.eegnet_encoder import EEGNetEncoder
from src.models.projection_head import EEGProjectionHead
from src.models.subject_adversary import GradientReversal, SubjectClassifier, dann_lambda

_GNN_NAMES = ("GNNConformerEncoder", "SpatialGraphEncoder", "build_electrode_graph")


def __getattr__(name):
    # torch_geometric is only needed for the GNN encoder, so import it on first use.
    if name in _GNN_NAMES:
        from src.models import spatial_gnn
        return getattr(spatial_gnn, name)
    raise AttributeError(f"module 'src.models' has no attribute '{name}'")


__all__ = [
    "EEGNetEncoder",
    "EEGConformerEncoder",
    "TemporalTransformer",
    "GNNConformerEncoder",
    "SpatialGraphEncoder",
    "build_electrode_graph",
    "EEGProjectionHead",
    "GradientReversal",
    "SubjectClassifier",
    "dann_lambda",
    "build_eeg_encoder",
    "ENCODER_TYPES",
    "NeuroVisionModel",
    "build_model",
]
