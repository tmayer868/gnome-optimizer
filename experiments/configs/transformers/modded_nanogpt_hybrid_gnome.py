"""Thunder ablation with ordinary GNOME on hidden matrices and the output head."""

from experiments.configs.transformers.modded_nanogpt_hybrid_3k import CONFIG as THREE_K

MATRIX_LR = 0.002

CONFIG = {
    **THREE_K,
    'steps': 3125,
    'hyperball': False,
    'coordinate_clip_limit': 0.2,
    'lr': MATRIX_LR,
    'head_lr': MATRIX_LR,
    # This horizon controls both matrix groups even with hyperball disabled.
    'hyperball_lr_steps': 3200,
}
