from collections.abc import Sequence
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sentence_transformers.models import Pooling

from .dense_config import checkpoint_fingerprint


class DenseEncoder:
    def __init__(self, settings: dict, device: str = "cpu"):
        if settings["tokenizer"] != "checkpoint":
            raise ValueError("DenseEncoder requires the checkpoint tokenizer.")
        checkpoint = settings["checkpoint"]
        if "checkpoint_sha256" in settings:
            if checkpoint_fingerprint(Path(checkpoint)) != settings["checkpoint_sha256"]:
                raise ValueError(f"Local checkpoint checksum mismatch: {checkpoint}")
            self.model = SentenceTransformer(checkpoint, device=device, local_files_only=True)
        else:
            self.model = SentenceTransformer(checkpoint, revision=settings["revision"], device=device)

        self.query_prefix = settings["query_prefix"]
        self.document_prefix = settings["document_prefix"]
        self.dimensions = settings["dimensions"]

        if self.model.max_seq_length != settings["max_length"]:
            raise ValueError(
                f"Checkpoint sequence limit is {self.model.max_seq_length}, "
                f"but the configuration specifies {settings['max_length']}."
            )
        self.model.tokenizer.truncation_side = settings["truncation_side"]

        pooling = settings["pooling"]
        if pooling != "checkpoint":
            modes = [
                module.get_pooling_mode_str()
                for module in self.model.children()
                if isinstance(module, Pooling)
            ]
            if modes != [pooling]:
                raise ValueError(f"Expected {pooling} pooling, found {modes}.")

        if self.model.get_sentence_embedding_dimension() != self.dimensions:
            raise ValueError("Unexpected embedding dimension")

    def _encode(
        self,
        texts: Sequence[str],
        prefix: str,
    ) -> np.ndarray:
        if len(texts) == 0:
            return np.empty((0, self.dimensions), dtype=np.float32)

        prepared = [prefix + text for text in texts]

        embeddings = self.model.encode(
            prepared,
            batch_size=16,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
            prompt="",
        )
        if embeddings.shape != (len(texts), self.dimensions) or embeddings.dtype != np.float32:
            raise ValueError("Expected one float32 vector per input at the configured dimension.")
        if not np.allclose(np.linalg.norm(embeddings, axis=1), 1, rtol=0, atol=1e-5):
            raise ValueError("Expected finite, L2-normalized embeddings.")
        return embeddings

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts, self.document_prefix)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts, self.query_prefix)


def make_encoder(settings: dict, device: str = "cpu") -> DenseEncoder:
    return DenseEncoder(settings, device=device)
