"""Settings for experiments.pinns.poisson_pinn. Edit CONFIG, then run the module.

None keeps an existing automatic/default-dependent setting where supported.
"""

CONFIG = {
    # Choices: 'adamw', 'soap', 'gnome', 'soap+ssbroyden'.
    'optimizer': 'soap+ssbroyden',
    'seed': 0,
    'steps': 100_000,
    'n_pde': 6000,
    'n_bc_per_edge': 50,
    'fixed_dataset': False,
    'hidden': 56,
    'depth': 5,
    'arch': 'mlp',
    'fuse_every': 1,
    'dtype': 'float64',
    'diagnostics_every': 0,
    'diagnostics_params': None,
    'measure_rho_every': 0,
    'measure_rho_samples': 256,
    'measure_rho_kron_floor': False,
    'log_every': 20,
    'runs_dir': 'runs',
    'quiet': False,
    # Each optimizer keeps its own hyperparameters and learning-rate schedule.
    'optimizers': {
        'adamw': {
            'lr': 0.01,
            'weight_decay': 1e-08,
            'warmup_steps': 200,
            'cosine_decay': 0.1,
        },
        'soap': {
            'precondition_frequency': 10,
            'shampoo_beta': None,  # follows beta2
            'lr': 0.01,
            'beta1': 0.95,
            'beta2': 0.99,
            'weight_decay': 1e-08,
            'warmup_steps': 200,
            'cosine_decay': 0.1,
        },
        'gnome': {
            'precondition_frequency': 10,
            'shampoo_beta': None,  # follows beta2
            'partition_residuals': False,
            'basis_transport': 'overlap',
            'aux_frac': 0.1,
            'lr': 0.025,
            'trust_region': 0.01,
            'eps': 1e-20,
            'beta1': 0.99,
            'beta2': 0.99,
            'weight_decay': 1e-08,
            'warmup_steps': 200,
            'cosine_decay': 0.1,
        },
        'soap+ssbroyden': {
            'precondition_frequency': 10,
            'shampoo_beta': None,  # follows beta2
            'lr': 0.01,
            'beta1': 0.95,
            'beta2': 0.99,
            'weight_decay': 1e-08,
            'warmup_steps': 200,
            'cosine_decay': 0.1,
            'soap_steps': 0,
            'ssbroyden_lr': 1.0,
            'ssbroyden_tolerance_grad': 1e-10,
        },
    },
    # Input features: 'none', 'periodic', or 'fourier'.
    'embedding': 'none',
    # Even number of random Fourier features.
    'embed_dim': 32,
    # Initial standard deviation of the frozen Fourier projection.
    'embed_scale': 1.0,
    'fix_after': None,
}
