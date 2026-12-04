import json
import os
from pathlib import Path

import numpy as np
import pytest

from intelligent_product_search.retrieval.encoder import DenseEncoder

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs/dense"


@pytest.mark.skipif(
    os.environ.get("RUN_DENSE_CHECKPOINT_TESTS") != "1",
    reason="Requires the four pinned checkpoints in the local Hugging Face cache.",
)
@pytest.mark.parametrize(
    ("model", "limit", "pooling", "query_prefix", "document_prefix"),
    [
        ("minilm", 256, "mean", "", ""),
        ("msmarco", 384, "mean", "", ""),
        ("bge", 512, "cls", "Represent this sentence for searching relevant passages: ", ""),
        ("e5", 512, "mean", "query: ", "passage: "),
    ],
)
def test_pinned_checkpoint_inference(model, limit, pooling, query_prefix, document_prefix):
    import torch
    from sentence_transformers.models import Pooling
    from transformers import AutoTokenizer

    settings = json.loads((CONFIG_DIR / f"d2_{model}_f2.json").read_text())["encoder"]
    encoder = DenseEncoder(settings)
    tokenizer = AutoTokenizer.from_pretrained(
        settings["checkpoint"], revision=settings["revision"], local_files_only=True
    )
    transformer = encoder.model[0].auto_model
    assert transformer.config._commit_hash == settings["revision"]
    assert encoder.model.device.type == "cpu"
    assert encoder.model.max_seq_length == limit
    assert encoder.model.tokenizer.truncation_side == "right"
    assert [
        module.get_pooling_mode_str()
        for module in encoder.model.children()
        if isinstance(module, Pooling)
    ] == [pooling]

    texts = ["Oak SHELF - 24 inches", "Lamp " * 550 + "cut this tail"]
    for encode, prefix in (
        (encoder.encode_queries, query_prefix),
        (encoder.encode_documents, document_prefix),
    ):
        formatted = [(prefix + text).strip() for text in texts]
        tokens = tokenizer(
            formatted, padding=True, truncation=True, max_length=limit, return_tensors="pt"
        )
        actual_tokens = encoder.model.tokenize(formatted)
        assert tokens["attention_mask"].sum(dim=1).tolist()[1] == limit
        assert (
            tokenizer(formatted[1], truncation=False, verbose=False)["input_ids"][: limit - 1]
            == tokens["input_ids"][1, :-1].tolist()
        )
        for key in tokens:
            torch.testing.assert_close(actual_tokens[key], tokens[key])

        with torch.inference_mode():
            hidden = transformer(**tokens).last_hidden_state
            if pooling == "cls":
                pooled = hidden[:, 0]
            else:
                mask = tokens["attention_mask"].unsqueeze(-1)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
            expected = torch.nn.functional.normalize(pooled, dim=1).numpy()

        vectors = encode(texts)
        assert vectors.shape == (2, 384)
        assert vectors.dtype == np.float32
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6)
        np.testing.assert_allclose(vectors, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize(
    "vectors",
    [
        np.ones((1, 2), dtype=np.float64),
        np.ones((1, 3), dtype=np.float32),
        np.zeros((1, 2), dtype=np.float32),
        np.full((1, 2), np.nan, dtype=np.float32),
    ],
)
def test_encoder_rejects_invalid_vectors(monkeypatch, vectors):
    from intelligent_product_search.retrieval import encoder as encoder_module

    class Model:
        max_seq_length = 256

        def __init__(self, *args, **kwargs):
            from types import SimpleNamespace

            self.tokenizer = SimpleNamespace()

        def get_sentence_embedding_dimension(self):
            return 2

        def encode(self, *args, **kwargs):
            return vectors

    monkeypatch.setattr(encoder_module, "SentenceTransformer", Model)
    settings = json.loads((CONFIG_DIR / "d2_minilm_f2.json").read_text())["encoder"]
    encoder = DenseEncoder(settings | {"dimensions": 2})
    with pytest.raises(ValueError, match="Expected"):
        encoder.encode_documents(["Oak shelf"])
