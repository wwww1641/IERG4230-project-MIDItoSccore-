"""Training subpackage: CNN transcription model + training + inference."""
from .model import TranscriptionCNN, MODEL_CONFIG
from .pipeline import TranscriptionPipeline, TranscriptionResult, build_pipeline

__all__ = [
    "TranscriptionCNN", "MODEL_CONFIG",
    "TranscriptionPipeline", "TranscriptionResult", "build_pipeline",
]
