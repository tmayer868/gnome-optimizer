"""One Gnome optimizer with separate Hyperball and ordinary parameter groups."""

from experiments.configs.transformers.modded_nanogpt_gnome_h import CONFIG as GNOME_H

CONFIG = {
    **GNOME_H,
    'hyperball_aux_optimizer': 'gnome',
    'log_every': 1,

    # GNOME-H: Q, K, V, attention output and both MLP matrices in every block.
    # Weight decay is always zero for these fixed-norm matrices.
    'hyperball_lr': 0.018,
    'hyperball_lr_steps': 3200,
    'hyperball_lr_pow': 1.25,
    'hyperball_trust_region': 1.0,
    'hyperball_beta1': 0.9,
    'hyperball_beta2': 0.99,
    'hyperball_eps': 1e-18,
    'hyperball_shampoo_beta': 0.99,
    'hyperball_precondition_frequency': 1,
    'hyperball_max_precond_dim': 4096,
    'hyperball_use_soap_basis': False,

    # Ordinary GNOME: token embedding, output head, biases and RMSNorm gains.
    'fp32_embedding': True,
    'lr': 0.002,
    'lr_schedule': 'linear',
    'cooldown_frac': 0.4,
    'weight_decay': 0.01,
    'trust_region': 1.0,
    'beta1': 0.9,
    'beta2': 0.99,
    'eps': 1e-18,
    'shampoo_beta': 0.99,
    'precondition_frequency': 1,
    'max_precond_dim': 4096,
    'use_soap_basis': False,
}
