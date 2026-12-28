"""Thunder ablation with ordinary GNOME on hidden matrices and the output head."""

from experiments.configs.transformers.modded_nanogpt_hybrid import CONFIG as HYBRID

CONFIG = {
    **HYBRID,
    'hyperball': False,
    'lr': 0.002,       # Hidden matrices retain the 3,200-step polynomial schedule.
    'head_lr': 0.002,  # Output head retains the linear cooldown.
}
