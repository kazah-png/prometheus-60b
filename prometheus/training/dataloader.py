"""Tokenised corpus loading and sequence packing for 262k-token pre-training.

Two on-disk formats, both memory-mapped:

``.bin``  raw little-endian token ids (uint16 or uint32), no header.
``.idx``  uint64 pairs ``(offset, length)`` per document, written by
          :func:`build_index` or by the preprocessing job.

Packing concatenates documents into fixed ``seq_len`` rows and records the
document id of every token so the model can apply a **block-diagonal** causal
mask: tokens from document *j* never attend to document *i* even when they share
a packed row.  Without that, packing silently teaches the model to leak across
documents — a classic and expensive bug.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset


DTYPES = {
    "uint16": np.uint16,
    "uint32": np.uint32,
    "int32": np.int32,
}


def write_synthetic_corpus(
    path: Path,
    n_docs: int = 64,
    doc_len: Tuple[int, int] = (32, 192),
    vocab_size: int = 1024,
    seed: int = 0,
    dtype: str = "uint32",
    kind: str = "uniform",
) -> Tuple[Path, Path]:
    """Create a deterministic corpus + index (used by tests and CI smoke runs).

    ``kind="uniform"`` draws i.i.d. tokens (nothing to learn beyond unigram
    statistics); ``kind="affine"`` starts each document at a random token and
    continues with ``t[i+1] = (31 * t[i] + 7) mod vocab``, a deterministic
    transition a language model can learn, so loss curves on it are meaningful.
    """
    if kind not in ("uniform", "affine"):
        raise ValueError(f"unknown synthetic corpus kind {kind!r}")
    rng = np.random.default_rng(seed)
    path = Path(path)
    tokens_path = path.with_suffix(".bin")
    index_path = path.with_suffix(".idx")
    docs = []
    with open(tokens_path, "wb") as fh:
        offset = 0
        for _ in range(n_docs):
            n = int(rng.integers(doc_len[0], doc_len[1] + 1))
            if kind == "uniform":
                ids = rng.integers(0, vocab_size, size=n, dtype=DTYPES[dtype])
            else:
                seq = np.empty(n, dtype=np.int64)
                seq[0] = rng.integers(0, vocab_size)
                for i in range(1, n):
                    seq[i] = (31 * seq[i - 1] + 7) % vocab_size
                ids = seq.astype(DTYPES[dtype])
            fh.write(ids.tobytes())
            docs.append((offset, n))
            offset += n
    np.asarray(docs, dtype=np.uint64).tofile(index_path)
    return tokens_path, index_path


def build_index(tokens_path: Path, index_path: Path, boundaries: Sequence[int]) -> None:
    """Write ``(offset, length)`` pairs from explicit document boundaries."""
    bounds = [0, *boundaries]
    pairs = [(bounds[i], bounds[i + 1] - bounds[i]) for i in range(len(bounds) - 1)]
    np.asarray(pairs, dtype=np.uint64).tofile(index_path)


@dataclass
class CorpusStats:
    tokens: int
    documents: int
    dtype: str

    @property
    def gib(self) -> float:
        itemsize = np.dtype(self.dtype).itemsize
        return self.tokens * itemsize / 1024**3


class TokenizedCorpus:
    """Memory-mapped token store with a document index."""

    def __init__(self, bin_path: Path, index_path: Path, dtype: str = "uint32") -> None:
        if dtype not in DTYPES:
            raise ValueError(f"dtype must be one of {sorted(DTYPES)}")
        self.bin_path = Path(bin_path)
        self.index_path = Path(index_path)
        self.dtype_name = dtype
        self._tokens = np.memmap(self.bin_path, dtype=DTYPES[dtype], mode="r")
        idx = np.fromfile(self.index_path, dtype=np.uint64)
        if idx.size % 2:
            raise ValueError("index file must contain (offset, length) pairs")
        self._index = idx.reshape(-1, 2)
        if len(self._index):
            end = int((self._index[:, 0] + self._index[:, 1]).max())
            if end > len(self._tokens):
                raise ValueError("index points past the end of the token file")

    def __len__(self) -> int:
        return len(self._index)

    @property
    def stats(self) -> CorpusStats:
        return CorpusStats(tokens=len(self._tokens), documents=len(self._index), dtype=self.dtype_name)

    def document(self, i: int) -> np.ndarray:
        off, n = self._index[i]
        return np.asarray(self._tokens[int(off) : int(off + n)])

    def slice(self, start: int, length: int) -> np.ndarray:
        return np.asarray(self._tokens[start : start + length])


@dataclass
class PackedSample:
    input_ids: torch.Tensor
    labels: torch.Tensor
    doc_ids: torch.Tensor

    def __len__(self) -> int:
        return int(self.input_ids.numel())


def pack_documents(
    docs: Sequence[np.ndarray],
    seq_len: int,
    pad_id: int = 0,
    eos_id: Optional[int] = None,
) -> List[PackedSample]:
    """Greedily pack documents into ``seq_len`` rows.

    Documents longer than ``seq_len`` are split at row boundaries (a split
    document keeps its id, so attention remains causal *within* it).
    """
    rows: List[Tuple[List[np.ndarray], List[int]]] = []
    cur: List[np.ndarray] = []
    cur_ids: List[int] = []
    cur_len = 0

    def flush() -> None:
        nonlocal cur, cur_ids, cur_len
        if cur_len:
            rows.append((cur, cur_ids))
        cur, cur_ids, cur_len = [], [], 0

    for doc_id, doc in enumerate(docs):
        if eos_id is not None:
            doc = np.concatenate([np.asarray(doc, dtype=np.int64), np.array([eos_id], dtype=np.int64)])
        pos = 0
        while pos < len(doc):
            room = seq_len - cur_len
            take = min(room, len(doc) - pos)
            cur.append(doc[pos : pos + take])
            cur_ids.append(doc_id)
            cur_len += take
            pos += take
            if cur_len == seq_len:
                flush()
    flush()  # trailing partial row is padded below, never dropped

    out: List[PackedSample] = []
    for chunks, ids in rows:
        tokens = np.concatenate(chunks).astype(np.int64)
        doc_of_token = np.concatenate([np.full(len(c), i, dtype=np.int64) for c, i in zip(chunks, ids)])
        if len(tokens) < seq_len:
            pad = seq_len - len(tokens)
            tokens = np.concatenate([tokens, np.full(pad, pad_id, dtype=np.int64)])
            doc_of_token = np.concatenate([doc_of_token, np.full(pad, -1, dtype=np.int64)])
        out.append(
            PackedSample(
                input_ids=torch.from_numpy(tokens),
                labels=torch.from_numpy(tokens.copy()),
                doc_ids=torch.from_numpy(doc_of_token),
            )
        )
    return out


def mask_cross_document_labels(labels: torch.Tensor, doc_ids: torch.Tensor, ignore_index: int = -100) -> torch.Tensor:
    """Labels with no-loss positions set to ``ignore_index``.

    The model predicts ``labels[:, t]`` from position ``t - 1``.  That target is
    meaningless when ``t`` is padding (``doc_id == -1``) or the first token of a
    new packed document (its context belongs to another document, which the
    block-diagonal mask hides).  Works on ``[T]`` or ``[B, T]``.
    """
    out = labels.clone()
    out[doc_ids < 0] = ignore_index
    boundary = torch.zeros_like(doc_ids, dtype=torch.bool)
    boundary[..., 1:] = doc_ids[..., 1:] != doc_ids[..., :-1]
    out[boundary] = ignore_index
    return out


def block_diagonal_mask(doc_ids: torch.Tensor, pad_id: int = -1) -> torch.Tensor:
    """Additive attention bias ``[1, 1, T, T]`` for packed rows.

    Same document -> causal; different document -> ``-inf``; padding columns are
    masked for every real query.  A padding *query* attends only to itself:
    a fully ``-inf`` row would make softmax return NaN, and even though its
    label is ignored, ``0 * NaN`` would poison every gradient in backward.
    """
    t = doc_ids.shape[-1]
    same_doc = doc_ids[:, None] == doc_ids[None, :]
    causal = torch.ones(t, t, dtype=torch.bool, device=doc_ids.device).tril()
    keep = same_doc & causal & (doc_ids[None, :] != pad_id)
    pad_query = doc_ids == pad_id
    keep = keep | (torch.eye(t, dtype=torch.bool, device=doc_ids.device) & pad_query[:, None])
    bias = torch.zeros(t, t, dtype=torch.float32, device=doc_ids.device)
    bias = bias.masked_fill(~keep, float("-inf"))
    return bias.unsqueeze(0).unsqueeze(0)


class PackedSequenceDataset(Dataset):
    """Map-style dataset over a deterministic, sharded document permutation."""

    def __init__(
        self,
        corpus: TokenizedCorpus,
        seq_len: int,
        seed: int = 0,
        pad_id: int = 0,
        eos_id: Optional[int] = None,
        max_samples: Optional[int] = None,
    ) -> None:
        self.corpus = corpus
        self.seq_len = seq_len
        self.seed = seed
        self.pad_id = pad_id
        docs = [corpus.document(i) for i in range(len(corpus))]
        self.samples = pack_documents(docs, seq_len, pad_id=pad_id, eos_id=eos_id)
        if max_samples is not None:
            self.samples = self.samples[:max_samples]
        if not self.samples:
            raise ValueError("no packed samples produced (corpus smaller than seq_len?)")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        s = self.samples[idx]
        return {"input_ids": s.input_ids, "labels": s.labels, "doc_ids": s.doc_ids}

    def epoch_order(self, epoch: int = 0) -> List[int]:
        rng = np.random.default_rng(self.seed + epoch)
        return rng.permutation(len(self)).tolist()


def collate(samples: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    input_ids = torch.stack([s["input_ids"] for s in samples])
    labels = torch.stack([s["labels"] for s in samples])
    doc_ids = torch.stack([s["doc_ids"] for s in samples])
    biases = torch.cat([block_diagonal_mask(d, pad_id=-1) for d in doc_ids], dim=0)
    return {"input_ids": input_ids, "labels": labels, "doc_ids": doc_ids, "attn_bias": biases}


class StreamingPackedDataset(IterableDataset):
    """Infinite packing stream for single-pass pre-training."""

    def __init__(self, corpus: TokenizedCorpus, seq_len: int, seed: int = 0, pad_id: int = 0) -> None:
        self.corpus = corpus
        self.seq_len = seq_len
        self.seed = seed
        self.pad_id = pad_id

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        rng = np.random.default_rng(self.seed)
        order = rng.permutation(len(self.corpus)).tolist()
        buffer: List[np.ndarray] = []
        buffer_ids: List[int] = []
        length = 0
        for doc_id in order:
            doc = self.corpus.document(doc_id)
            buffer.append(doc)
            buffer_ids.append(doc_id)
            length += len(doc)
            while length >= self.seq_len:
                merged = np.concatenate(buffer)
                chunk, rest = merged[: self.seq_len], merged[self.seq_len :]
                # rebuild the id list for the remainder
                ids_flat = np.concatenate(
                    [np.full(len(b), i, dtype=np.int64) for b, i in zip(buffer, buffer_ids)]
                )
                doc_chunk = ids_flat[: self.seq_len]
                rest_ids = ids_flat[self.seq_len :]
                buffer, buffer_ids = [], []
                for i in np.unique(rest_ids):
                    buffer.append(rest[i == rest_ids])
                    buffer_ids.append(int(i))
                length = len(rest)
                yield {
                    "input_ids": torch.from_numpy(chunk.astype(np.int64)),
                    "labels": torch.from_numpy(chunk.astype(np.int64)),
                    "doc_ids": torch.from_numpy(doc_chunk),
                }


__all__ = [
    "TokenizedCorpus",
    "PackedSequenceDataset",
    "StreamingPackedDataset",
    "PackedSample",
    "pack_documents",
    "block_diagonal_mask",
    "mask_cross_document_labels",
    "collate",
    "write_synthetic_corpus",
    "build_index",
    "CorpusStats",
]
