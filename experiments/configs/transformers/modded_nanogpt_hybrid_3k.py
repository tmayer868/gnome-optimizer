"""Full-size GNOME-H targeting validation loss below 3.28 within 3,000 steps."""

from experiments.configs.transformers.modded_nanogpt_hybrid import CONFIG as HYBRID

CONFIG = {
    **HYBRID,
    'steps': 3000,
    # Keep the same fraction of the hidden polynomial schedule (3125 / 3200).
    'hyperball_lr_steps': 3072,
}
