"""Read the official GPT-2 FineWeb shards without loading them all into RAM."""

from pathlib import Path

import numpy as np
import torch

DATASET_REPO = "kjj0/fineweb10B-gpt2"
HEADER_BYTES = 256 * 4
MAX_TRAIN_SHARDS = 103


def shard_info(path):
    path = Path(path)
    header = np.fromfile(path, dtype="<i4", count=256)
    if len(header) != 256 or header[0] != 20240520 or header[1] != 1:
        raise ValueError(f"Invalid FineWeb shard header: {path}")
    count = int(header[2])
    if count <= 0 or path.stat().st_size != HEADER_BYTES + 2 * count:
        raise ValueError(f"FineWeb shard size does not match token count: {path}")
    return count


def _capacity(tokens, batch_tokens):
    # Upstream advances shards when pos + batch + 1 >= len(tokens).
    return max(0, (tokens - 2) // batch_tokens)


class TokenStream:
    """Sequential shard traversal matching upstream's boundary/tail behavior.

    A step is a contiguous global batch. Microbatching is applied afterward,
    so changing device memory or microbatch size cannot change the token stream.
    Exhaustion is an error, never an implicit wrap back to earlier training data.
    """
    def __init__(self, pattern, batch_tokens, seq_len, vocab_size=50304):
        import glob

        paths = sorted(glob.glob(str(pattern))) if isinstance(pattern, (str, Path)) else pattern
        self.files = [Path(p) for p in paths]
        if not self.files:
            raise FileNotFoundError(f"No FineWeb shards match {pattern}; set download_shards=None to fetch them")
        self.counts = [shard_info(p) for p in self.files]
        if batch_tokens <= 0 or seq_len <= 0 or batch_tokens % seq_len:
            raise ValueError("batch_tokens must be a positive multiple of seq_len")
        self.batch_tokens, self.seq_len = batch_tokens, seq_len
        self.vocab_size = vocab_size
        self.capacity = sum(_capacity(n, batch_tokens) for n in self.counts)
        self.reset()

    def reset(self):
        self.file_index, self.position = 0, 0
        self.tokens = None

    def state_dict(self):
        return dict(file_index=self.file_index, position=self.position,
                    shards=[(p.name, n) for p, n in zip(self.files, self.counts)])

    def load_state_dict(self, state):
        index, position = state["file_index"], state["position"]
        shards = self.state_dict()["shards"]
        # A longer run may have fetched additional shards at the end.
        overlap = min(len(shards), len(state["shards"]))
        if not 0 <= index < overlap or shards[:overlap] != state["shards"][:overlap]:
            raise ValueError("Training shards differ from the checkpoint")
        if not 0 <= position < self.counts[index] or position % self.batch_tokens:
            raise ValueError("Invalid checkpoint token position")
        self.file_index, self.position, self.tokens = index, position, None

    def next_batch(self):
        while self.file_index < len(self.files):
            if self.position + self.batch_tokens + 1 >= self.counts[self.file_index]:
                self.file_index += 1
                self.position, self.tokens = 0, None
                continue
            if self.tokens is None:
                self.tokens = np.memmap(self.files[self.file_index], mode="r", dtype="<u2",
                                        offset=HEADER_BYTES)
            buf = np.array(self.tokens[self.position:self.position + self.batch_tokens + 1],
                           dtype=np.int64)
            self.position += self.batch_tokens
            if buf.max() >= self.vocab_size:
                raise ValueError("Shard token ID exceeds configured vocabulary")
            data = torch.from_numpy(buf)
            return (data[:-1].view(-1, self.seq_len), data[1:].view(-1, self.seq_len))
        raise RuntimeError("FineWeb training shards exhausted; download more shards")


def _ensure_shard(path):
    if not path.exists():
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise ImportError(f"Missing {path.name}. Install huggingface-hub or run with "
                              "uv run --extra nanogpt to download FineWeb.") from exc
        print(f"[FineWeb] Downloading {path.name}", flush=True)
        hf_hub_download(repo_id=DATASET_REPO, repo_type="dataset", filename=path.name,
                        local_dir=str(path.parent))
    return shard_info(path)


def prepare_shards(directory, *, steps, batch_tokens, val_tokens, min_shards=1):
    """Ensure a contiguous prefix of official shards covers the run, including dropped tails."""
    directory = Path(directory)
    validation = directory / "fineweb_val_000000.bin"
    if not _capacity(_ensure_shard(validation), val_tokens):
        raise ValueError(f"FineWeb validation shard cannot supply {val_tokens} validation tokens")

    training = []
    capacity = 0
    for index in range(1, MAX_TRAIN_SHARDS + 1):
        path = directory / f"fineweb_train_{index:06d}.bin"
        capacity += _capacity(_ensure_shard(path), batch_tokens)
        training.append(path)
        if index >= min_shards and capacity >= steps:
            return training, [validation]
    raise ValueError(f"Only {capacity} complete training batches available for {steps} steps "
                     f"across all {MAX_TRAIN_SHARDS} FineWeb shards")


class SyntheticStream:
    """Deterministic offline plumbing check; never a benchmark data source."""
    def __init__(self, batch_tokens, seq_len, vocab_size, seed):
        self.batch_tokens, self.seq_len, self.vocab_size = batch_tokens, seq_len, vocab_size
        self.seed = seed
        self.capacity = float("inf")
        self.reset()

    def reset(self):
        self.generator = torch.Generator().manual_seed(self.seed)

    def state_dict(self):
        return {"rng": self.generator.get_state()}

    def load_state_dict(self, state):
        self.generator.set_state(state["rng"])

    def next_batch(self):
        data = torch.randint(self.vocab_size, (self.batch_tokens + 1,), generator=self.generator)
        return data[:-1].view(-1, self.seq_len), data[1:].view(-1, self.seq_len)
