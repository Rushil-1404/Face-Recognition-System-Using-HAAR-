import os

from .base_recognizer import BaseRecognizer, RecognitionResult
from .lbph_recognizer import LBPHRecognizer


def build_recognizer(backend: str, config: dict):
    backend = backend.lower()
    if backend == 'lbph':
        rec = LBPHRecognizer(
            threshold=config.get('threshold', 80.0),
            unknown_label=config.get('unknown_label', 'Unknown')
        )
        model_path = config.get('model_path', '')
        if model_path and os.path.isfile(model_path):
            rec.load(model_path)
        return rec
    elif backend == 'embedding':
        from .embedding_recognizer import EmbeddingRecognizer
        return EmbeddingRecognizer(
            threshold=config.get('threshold', 0.65),
            unknown_label=config.get('unknown_label', 'Unknown'),
            embeddings_path=config.get('embeddings_path', '')
        )
    else:
        raise ValueError(f"Unknown recognition backend: {backend}")
