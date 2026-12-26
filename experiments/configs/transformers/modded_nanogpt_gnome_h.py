"""Track 3 #27, SOAPH_run1, with GNOME-H replacing SOAP-H on hidden matrices."""

from experiments.configs.transformers.modded_nanogpt import CONFIG as BASE_CONFIG

CONFIG = {
    **BASE_CONFIG,
    'seed': 1,
    'device': 'cuda',
    'dtype': 'bfloat16',
    'fp32_embedding': False,
    'compile': True,
    'microbatch_size': 16,
    'steps': 3125,
    'log_every': 1,
    'save_checkpoint': True,
    'initialization': 'soap_h',

    # Hidden matrices. The published schedule runs longer than training.
    'optimizer': 'gnome_hutchinson',
    'hyperball': True,
    # Log-cosine trust radius. Set decay steps to 0 to use the fixed trust_region.
    'trust_region_max': 100.0,
    'trust_region_min': 1.0,
    'trust_region_decay_steps': 500,
    'coordinate_clip': True,
    'hyperball_lr': 0.018,
    'hyperball_lr_steps': 3200,
    'lr_pow': 1.25,
    'min_lr_frac': 0.0,
    'weight_decay': 0.0,
    'beta1': 0.9,
    'beta2': 0.99,
    'use_soap_basis': False,
    'shampoo_beta': 0.99,
    'eps': 1e-8,
    'precondition_frequency': 1,

    # Auxiliary AdamW uses summed gradients and its own linear cooldown.
    'lr_schedule': 'linear',
    'cooldown_frac': 0.4,
    'embed_lr': 0.3,
    'head_lr': 1 / 320,
    'scalar_lr': 0.01,
    'aux_weight_decay': 0.0,
}
