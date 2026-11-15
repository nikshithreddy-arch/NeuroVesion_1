"""Evaluation utilities for NeuroVision."""

from src.evaluation.faiss_index import ImageIndex
from src.evaluation.metrics import compute_ranks, retrieval_metrics
from src.evaluation.retrieval import embed_eeg_dataset, embed_images, evaluate_retrieval
from src.evaluation.signal_averaged import evaluate_signal_averaged

__all__ = [
    "ImageIndex",
    "compute_ranks",
    "retrieval_metrics",
    "embed_eeg_dataset",
    "embed_images",
    "evaluate_retrieval",
    "evaluate_signal_averaged",
]
