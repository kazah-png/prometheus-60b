"""Packing, memmap corpus loading, and block-diagonal attention masks."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from prometheus.training.dataloader import (
    PackedSequenceDataset,
    StreamingPackedDataset,
    TokenizedCorpus,
    block_diagonal_mask,
    build_index,
    collate,
    mask_cross_document_labels,
    pack_documents,
    write_synthetic_corpus,
)


@pytest.fixture()
def corpus(tmp_path):
    bin_p, idx_p = write_synthetic_corpus(tmp_path / "corpus", n_docs=20, doc_len=(16, 48), vocab_size=512, seed=3)
    return TokenizedCorpus(bin_p, idx_p)


def test_corpus_memmap_roundtrip(corpus):
    assert len(corpus) == 20
    assert corpus.stats.documents == 20
    doc0 = corpus.document(0)
    assert doc0.dtype == np.uint32
    assert np.array_equal(corpus.slice(0, len(doc0)), doc0)


def test_index_validation(tmp_path):
    bin_p = tmp_path / "x.bin"
    np.arange(10, dtype=np.uint32).tofile(bin_p)
    bad = tmp_path / "x.idx"
    np.asarray([(0, 100)], dtype=np.uint64).tofile(bad)
    with pytest.raises(ValueError):
        TokenizedCorpus(bin_p, bad)


def test_build_index_from_boundaries(tmp_path):
    tokens = tmp_path / "t.bin"
    np.arange(20, dtype=np.uint32).tofile(tokens)
    idx = tmp_path / "t.idx"
    build_index(tokens, idx, boundaries=[5, 12, 20])
    c = TokenizedCorpus(tokens, idx)
    assert len(c) == 3
    assert c.document(1).tolist() == list(range(5, 12))


def test_documents_are_packed_without_crossing_rows():
    docs = [np.arange(10), np.arange(10, 20), np.arange(20, 25)]
    samples = pack_documents(docs, seq_len=16)
    assert len(samples) == 2
    assert samples[0].input_ids.numel() == 16
    # first row: doc0 (10) + first 6 of doc1
    assert samples[0].doc_ids.tolist()[:10] == [0] * 10
    assert samples[0].doc_ids.tolist()[10:] == [1] * 6
    assert torch.equal(samples[0].input_ids, samples[0].labels)


def test_long_document_is_split_not_dropped():
    docs = [np.arange(40)]
    samples = pack_documents(docs, seq_len=16)
    assert len(samples) == 3
    total = sum(int(s.input_ids.numel()) for s in samples)
    assert total == 48  # 40 tokens + 8 padding
    # every real token belongs to doc 0; the padding tail is tagged -1
    assert all((s.doc_ids[s.doc_ids >= 0] == 0).all() for s in samples)
    assert int((samples[-1].doc_ids == -1).sum()) == 8


def test_eos_appended():
    docs = [np.arange(4)]
    samples = pack_documents(docs, seq_len=8, eos_id=99)
    assert samples[0].input_ids[4].item() == 99


def test_block_diagonal_mask_blocks_cross_document_attention():
    doc_ids = torch.tensor([0, 0, 1, 1, -1])
    bias = block_diagonal_mask(doc_ids)
    assert bias.shape == (1, 1, 5, 5)
    # token 0 can see itself but not token 2 (different document)
    assert bias[0, 0, 0, 0].item() == 0.0
    assert bias[0, 0, 0, 2].item() == float("-inf")
    # causal: token 2 cannot see the future token 3
    assert bias[0, 0, 2, 3].item() == float("-inf")
    # padding columns are invisible to every real token ...
    assert (bias[0, 0, :4, 4] == float("-inf")).all()
    # ... and a padding query sees only itself, so no row is fully masked
    assert bias[0, 0, 4, 4].item() == 0.0
    assert (bias[0, 0, 4, :4] == float("-inf")).all()


def test_no_attention_row_is_fully_masked_and_padding_grads_are_finite():
    """Regression: an all -inf padding row made softmax NaN and poisoned backward."""
    from prometheus.training.pretrain import tiny_config
    from prometheus.model.transformer import PrometheusForCausalLM

    doc_ids = torch.tensor([[0, 0, 0, 1, 1, -1, -1, -1]])
    bias = block_diagonal_mask(doc_ids[0])
    assert torch.isfinite(bias[0, 0]).any(dim=-1).all()
    torch.manual_seed(0)
    model = PrometheusForCausalLM(tiny_config())
    ids = torch.randint(0, 512, (1, 8))
    labels = mask_cross_document_labels(ids, doc_ids)
    assert labels.tolist()[0][3] == -100 and labels.tolist()[0][5:] == [-100] * 3
    out = model(ids, labels=labels, attn_bias=bias)
    out.loss.backward()
    assert torch.isfinite(out.loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_mask_is_causal_within_document():
    doc_ids = torch.zeros(6, dtype=torch.long)
    bias = block_diagonal_mask(doc_ids)[0, 0]
    for i in range(6):
        for j in range(6):
            expected = 0.0 if j <= i else float("-inf")
            assert bias[i, j].item() == expected


def test_packed_dataset_shapes_and_order(corpus):
    ds = PackedSequenceDataset(corpus, seq_len=32, seed=7)
    assert len(ds) > 0
    item = ds[0]
    assert item["input_ids"].shape == (32,)
    order_a = ds.epoch_order(0)
    order_b = ds.epoch_order(0)
    order_c = ds.epoch_order(1)
    assert order_a == order_b
    assert order_a != order_c


def test_collate_produces_batched_bias(corpus):
    ds = PackedSequenceDataset(corpus, seq_len=16, seed=0, max_samples=3)
    batch = collate([ds[i] for i in range(3)])
    assert batch["input_ids"].shape == (3, 16)
    assert batch["attn_bias"].shape == (3, 1, 16, 16)


def test_streaming_dataset_is_infinite_and_correct_shape(corpus):
    stream = StreamingPackedDataset(corpus, seq_len=16, seed=1)
    it = iter(stream)
    rows = [next(it) for _ in range(5)]
    assert all(r["input_ids"].numel() == 16 for r in rows)
    assert all(r["doc_ids"].numel() == 16 for r in rows)
