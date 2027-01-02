"""Modelos locais usados na busca. São carregados só quando necessários."""

from collections.abc import Callable
from functools import cache
from threading import Lock

import numpy as np

EMBEDDINGS = {
    "bge-m3": "BAAI/bge-m3",
    "minilm": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
}
RERANKER = "BAAI/bge-reranker-v2-m3"
_LOCK = Lock()  # os modelos atendem uma pergunta por vez


def _options() -> dict:
    import torch

    gpu = torch.cuda.is_available()
    return {
        "device": "cuda" if gpu else "cpu",
        "model_kwargs": {"torch_dtype": torch.float16} if gpu else {},
    }


@cache
def encoder(name: str) -> Callable[[list[str]], np.ndarray]:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBEDDINGS[name], **_options())
    model.max_seq_length = 128

    def encode(texts: list[str]) -> np.ndarray:
        with _LOCK:
            vectors = model.encode(
                texts,
                batch_size=256,
                normalize_embeddings=True,
                show_progress_bar=len(texts) > 5000,
            )
        return vectors.astype(np.float32)

    return encode


@cache
def reranker() -> Callable[[str, list[str]], list[float]]:
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(RERANKER, max_length=256, **_options())

    def rerank(question: str, texts: list[str]) -> list[float]:
        with _LOCK:
            return model.predict([(question, t) for t in texts], batch_size=64).tolist()

    return rerank
