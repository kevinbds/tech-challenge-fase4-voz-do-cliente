"""Busca por significado: embeddings guardados no ChromaDB."""

from collections.abc import Callable
from pathlib import Path

import chromadb
import numpy as np
import pandas as pd

from voice_of_customer.filters import NO_FILTERS, Filters, day_number

Encoder = Callable[[list[str]], np.ndarray]
_BATCH = 5000


class VectorSearch:
    def __init__(self, documents: pd.DataFrame, folder: Path, name: str, encode: Encoder):
        self._position = {id_: i for i, id_ in enumerate(documents["id"])}
        self._encode = encode
        client = chromadb.PersistentClient(
            path=str(folder), settings=chromadb.Settings(anonymized_telemetry=False)
        )
        self._collection = client.get_or_create_collection(
            name,
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine", "ef_construction": 200, "ef_search": 400}},
        )

    def index(self, documents: pd.DataFrame) -> int:
        """Grava os vetores que faltam. Textos iguais são codificados uma vez só."""
        existing = set(self._collection.get(include=[])["ids"])
        added = documents[~documents["id"].isin(existing)]
        if added.empty:
            return 0
        codes, unique = pd.factorize(added["text"])
        vectors = self._encode(list(unique))[codes]
        metadata = added[["score", "delivery_status", "category", "state"]].copy()
        metadata["purchase_date"] = [day_number(d) for d in added["purchase_date"]]
        metadata = metadata.to_dict("records")
        ids = added["id"].tolist()
        for i in range(0, len(ids), _BATCH):
            end = i + _BATCH
            self._collection.add(
                ids=ids[i:end], embeddings=vectors[i:end], metadatas=metadata[i:end]
            )
        return len(ids)

    def vectors(self) -> np.ndarray:
        """Vetores guardados, na ordem dos documentos."""
        result = np.zeros((len(self), 0), np.float32)
        for start in range(0, len(self), _BATCH):
            page = self._collection.get(limit=_BATCH, offset=start, include=["embeddings"])
            values = np.asarray(page["embeddings"], np.float32)
            if start == 0:
                result = np.zeros((len(self), values.shape[1]), np.float32)
            result[[self._position[id_] for id_ in page["ids"]]] = values
        return result

    def __len__(self) -> int:
        return self._collection.count()

    def search(self, question: str, k: int, filters: Filters = NO_FILTERS) -> list[int]:
        response = self._collection.query(
            query_embeddings=self._encode([question]),
            n_results=k,
            where=filters.to_chroma(),
            include=[],
        )
        return [self._position[id_] for id_ in response["ids"][0]]
