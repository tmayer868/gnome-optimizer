"""Branch a 3k hybrid checkpoint with slower GNOME decay and unchanged AdamW."""

import os

from experiments.configs.transformers.modded_nanogpt_hybrid_3k import CONFIG as THREE_K

CONFIG = {
    **THREE_K,
    'resume_from': os.environ.get('GNOME_3K_CHECKPOINT'),
    'anchor_gnome_lr': True,
    'lr_pow': 0.75,
}
