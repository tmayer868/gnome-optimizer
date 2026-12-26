"""GNOME-H for testing on an 8 GiB RTX 3070, preserving both batch sizes."""

from experiments.configs.transformers.modded_nanogpt_gnome_h import CONFIG as GNOME_H

CONFIG = {
    **GNOME_H,
    'microbatch_size': 1,
    'aux_batch_size': 5,
    'aux_microbatch_size': 1,
    'aux_vocab_chunk_size': 4096,
}
