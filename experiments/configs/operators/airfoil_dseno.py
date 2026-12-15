# Airfoil mesh to Mach number with D-SENO.
CONFIG = {
    'data_dir': 'experiments/data/airfoil',
    'n_train': 1000,
    'n_test': 200,
    'normalize': False,  # Train-only input and output statistics
    'dseno_width': 64,
    'dseno_dilations': [16, 56, 42, 36, 32, 24, 1],  # First spatial axis
    'dseno_dilations_y': [1, 2, 8, 12, 6, 2, 1],
    'optimizer': 'gnome',  # 'gnome', 'soap', 'adamw', or 'adam' (paper baseline)
    'loss': 'relative_l2',  # 'relative_l2' or 'mse'
    'relative_l2_smoothing': 1e-4,  # Reference Adam uses unsmoothed relative L2
    'steps': 25_000,
    'batch_size': 20,
    'optimizers': {
        'gnome': {
            'beta1': 0.95,
            'beta2': 0.99,
            'trust_region': 0.03,
            'eps': 1e-12,
            'basis_transport': 'overlap',
            'lr': 0.05,
            'warmup_steps': 200,
            'cosine_decay': 0.1,
            'weight_decay': 0.0,
            'aux_size': 4,
        },
        'soap': {
            'beta1': 0.95,
            'beta2': 0.99,
            'lr': 1e-3,
            'warmup_steps': 200,
            'cosine_decay': 0.1,
            'weight_decay': 0.0,
        },
        'adamw': {
            'lr': 1e-3,
            'warmup_steps': 200,
            'cosine_decay': 0.1,
            'weight_decay': 0.0,
        },
        'adam': {
            'lr': 1e-3,
            'weight_decay': 1e-4,
            'decay_epochs': 100,
            'decay_factor': 0.5,
        },
    },
    'seed': 0,
    'device': 'auto',
    'dtype': 'float32',
    'log_every': 50,
    'runs_dir': 'runs',
}
