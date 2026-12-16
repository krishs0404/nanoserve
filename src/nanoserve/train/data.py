"""Pre-training data. YOURS (Milestone 2), except the raw shard I/O at the top.

Pipeline:
    HF dataset (streamed)  --tokenize_to_shards-->  data/<name>/{train,val}_000000.bin (uint16)
    shards  --get_batch-->               random (x, y) windows      (simple; what CS336 A1 does)
    shards  --ShardedTokenLoader-->      sequential, rank-disjoint, resumable windows  (M2/M3 runs)

Format: a shard is a raw little-endian uint16 array of token ids (GPT-2 vocab < 65536),
documents concatenated with an EOS token *after* each document. No header: the token
count is file_size // 2. ``scripts/prepare_data.py`` drives ``tokenize_to_shards``.

Packing: windows of ``seq_len + 1`` tokens cut straight across document boundaries (the EOS
tells the model a new document starts). That wastes nothing; the cost is that attention can
see the previous document. Stretch: document masking (block-diagonal causal mask from EOS
positions), which modded-nanogpt does with FlexAttention.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import torch

TOKEN_DTYPE = np.uint16

# --------------------------------------------------------------------------- provided


def write_shard(path: str | Path, tokens: np.ndarray) -> None:
    """Write one shard (provided)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.asarray(tokens, dtype=TOKEN_DTYPE).tofile(path)


def open_shard(path: str | Path) -> np.ndarray:
    """Memory-map one shard read-only (provided). Returns a 1-D uint16 array."""
    return np.memmap(path, dtype=TOKEN_DTYPE, mode="r")


def list_shards(data_dir: str | Path, split: str) -> list[Path]:
    """Sorted ``{split}_*.bin`` files in ``data_dir`` (provided)."""
    files = sorted(Path(data_dir).glob(f"{split}_*.bin"))
    if not files:
        raise FileNotFoundError(f"no {split}_*.bin shards in {data_dir}")
    return files


# --------------------------------------------------------------------------- yours


def tokenize_to_shards(
    docs: Iterable[str],
    encode: Callable[[str], list[int]],
    eos_id: int,
    out_dir: str | Path,
    shard_tokens: int = 100_000_000,
    val_tokens: int = 0,
) -> dict[str, int]:
    """Stream documents into fixed-size shards. Returns {"train": n_tokens, "val": n_tokens}.

    Layout: the FIRST ``val_tokens`` tokens of the stream go to ``val_000000.bin`` (one val
    shard; split at a token boundary, mid-document is fine). Everything after goes to
    ``train_000000.bin``, ``train_000001.bin``, ... each exactly ``shard_tokens`` long except
    the last, which holds the remainder (no padding, nothing dropped).
    Each document contributes ``encode(doc) + [eos_id]``.

    Hints:
        - Never hold the whole dataset in memory: keep one shard-sized numpy buffer, fill
          it, flush with ``write_shard``, carry the overflow into the next one.
        - Check every id fits in uint16 (raise ValueError otherwise; a silent wrap-around
          is the classic bug here).
        - For real data, tokenizing is the bottleneck: ``scripts/prepare_data.py`` passes
          a batched ``encode``; a multiprocessing pool over documents is the next step.
    """
    raise NotImplementedError("M2: tokenize_to_shards")


def get_batch(
    data: np.ndarray,
    batch_size: int,
    seq_len: int,
    device: str | torch.device = "cpu",
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample ``batch_size`` random windows from a 1-D token array.

    Returns (x, y), both (batch_size, seq_len) int64 on ``device``, with
    ``y[b, t] == data[start_b + t + 1]`` and ``x[b, t] == data[start_b + t]``.
    Every start must satisfy ``0 <= start <= len(data) - seq_len - 1``, and every valid
    start must be possible. Draw starts with ``torch.randint(..., generator=generator)``
    so tests are reproducible.

    Hint: ``torch.from_numpy(data[s : s + seq_len + 1].astype(np.int64))`` per row, stack.
    On GPU, ``pin_memory()`` + ``.to(device, non_blocking=True)``.
    """
    raise NotImplementedError("M2: get_batch")


class ShardedTokenLoader:
    """Sequential loader over shards, split across data-parallel ranks, resumable.

    Each call to ``next_batch()`` returns (x, y) of shape (batch_size, seq_len) int64.

    Contract (the tests check exactly this):
        - Treat the shards of ``split`` as ONE token stream (concatenated in sorted order).
        - A "global step" consumes ``world_size * batch_size * seq_len`` consecutive tokens
          from the stream. Rank r takes the r-th contiguous chunk of ``batch_size * seq_len``
          tokens (plus 1 lookahead token for y), reshaped row-major into (batch_size, seq_len).
          So rank 0, step 0 gets x = stream[0 : B*T] and y = stream[1 : B*T + 1].
        - When fewer than ``world_size * B * T + 1`` tokens remain, wrap around to the start
          of the stream (a new epoch) and continue; ``epoch`` counts how many times.
        - ``state_dict()`` -> small dict of plain ints; ``load_state_dict(sd)`` on a fresh
          loader makes its next ``next_batch()`` identical to what the original would have
          returned. Checkpoints store this so a resumed run sees the same data.

    Hints: memmap shards lazily (``open_shard``); a batch may straddle two shards; keep a
    position (shard index, offset) rather than a global offset into a 10B-token stream.
    """

    def __init__(
        self,
        data_dir: str | Path,
        split: str,
        batch_size: int,
        seq_len: int,
        rank: int = 0,
        world_size: int = 1,
        device: str | torch.device = "cpu",
    ) -> None:
        raise NotImplementedError("M2: ShardedTokenLoader.__init__")

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError("M2: ShardedTokenLoader.next_batch")

    @property
    def epoch(self) -> int:
        raise NotImplementedError("M2: ShardedTokenLoader.epoch")

    def state_dict(self) -> dict[str, int]:
        raise NotImplementedError("M2: ShardedTokenLoader.state_dict")

    def load_state_dict(self, state: dict[str, int]) -> None:
        raise NotImplementedError("M2: ShardedTokenLoader.load_state_dict")
