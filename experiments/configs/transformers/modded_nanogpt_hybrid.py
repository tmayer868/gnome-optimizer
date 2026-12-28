"""Full-size GNOME-H with an ordinary GNOME output head on Thunder."""

from experiments.configs.transformers.modded_nanogpt_gnome_h import CONFIG as GNOME_H

HYBRID = {
    'gnome_head': True,
    'head_lr': 0.002,
    'aux_batch_size': 5,
    'trust_region': 1.0,
    'trust_region_decay_steps': 0,
    'trust_region_min': None,
    'trust_region_max': None,
    'coordinate_clip': True,
    'coordinate_clip_limit': 0.2,
    'eps': 1e-24,
}

# The parent supplies the hidden polynomial schedule, linear cooldown,
# GNOME betas, AdamW group rates, zero weight decay and CUDA settings.
CONFIG = {**GNOME_H, **HYBRID}
