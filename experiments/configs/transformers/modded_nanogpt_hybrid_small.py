"""49.3M model and 102.4M training tokens with the same hybrid update rules."""

from experiments.configs.transformers.modded_nanogpt_gnome_h_local_cuda import CONFIG as SMALL
from experiments.configs.transformers.modded_nanogpt_hybrid import HYBRID

CONFIG = {
    **SMALL,
    **HYBRID,
    'head_lr': 0.002,
    'trust_region': 1.0,
    'trust_region_decay_steps': 0,
    'trust_region_min': None,
    'trust_region_max': None,
}
