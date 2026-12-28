"""Full-size GNOME-H targeting validation loss below 3.28 within 3,000 steps."""

from experiments.configs.transformers.modded_nanogpt_hybrid import CONFIG as HYBRID

STEPS = 3000
COOLDOWN_START = 1250

CONFIG = {
    **HYBRID,
    'steps': STEPS,
    'head_uses_hidden_schedule': True,
    # Only AdamW embeddings and scalars use the linear cooldown.
    'cooldown_frac': 1 - COOLDOWN_START / STEPS,
    # Keep the same fraction of the hidden polynomial schedule (3125 / 3200).
    'hyperball_lr_steps': 3072,
}
