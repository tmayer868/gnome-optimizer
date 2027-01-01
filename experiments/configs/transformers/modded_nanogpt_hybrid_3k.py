"""Full-size GNOME-H targeting validation loss below 3.28 within 3,000 steps."""

from experiments.configs.transformers.modded_nanogpt_hybrid import CONFIG as HYBRID

CONFIG = {
    **HYBRID,
    'steps': 3000,
    'head_uses_hidden_schedule': True,
    'head_lr': 0.002,
    'basis_transport': 'soap',
    # Fixed for both GNOME groups throughout training.
    'beta1': 0.9,
    'beta2': 0.95,
    'shampoo_beta': 0.95,
    'norm_free': True,
    'coordinate_clip_limit': 1.0,
    # SOAP-H's AdamW cooldown spans steps 1875 to 3125, even on the shorter run.
    'aux_lr_steps': 3125,
    'cooldown_frac': 0.4,
    # Keep the same fraction of the hidden polynomial schedule (3125 / 3200).
    'hyperball_lr_steps': 3072,
}
