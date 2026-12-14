# Supervised Darcy operator learning on the original train/test splits.
CONFIG = {
    'train_mat': 'experiments/data/piececonst_r421_N1024_smooth1.mat',
    'test_mat': 'experiments/data/piececonst_r421_N1024_smooth2.mat',
    'n_train': 1000,
    'n_test': 200,
    'stride': 5,
    'arch': 'dseno',  # 'fno' or 'dseno'
    'normalize': False,  # None uses raw FNO or normalized D-SENO. True/False overrides either.
    # FNO
    'width': 32,
    'modes': 24,
    'layers': 4,
    # D-SENO (one residual block per dilation)
    'dseno_width': 48,
    'dseno_dilations': [1, 3, 5, 9, 13, 19],
    'optimizer': 'gnome',  # 'gnome', 'soap', 'adamw', or 'soap+ssbroyden'
    'loss': 'relative_l2',  # 'mse' or 'relative_l2'; shared by all optimizers and phases.
    'relative_l2_smoothing': 1e-4,  # Positive tau; separate from Gnome's eps.
    'steps': 25000,
    'batch_size': 16,
    'optimizers': {
        'gnome': {
            'beta1': 0.95,
            'beta2': 0.99,
            'trust_region': .03,  # <= 0 disables the trust region.
            'eps': 1e-12,
            'basis_transport': 'overlap',
            'lr': 5e-2,
            'warmup_steps': 200,
            'cosine_decay': 0.10,
            'weight_decay': 0.0,
            'aux_size': 4,  # Disjoint from the main batch.
        },
        'soap': {
            'beta1': 0.95,
            'beta2': 0.99,
            'lr': 7e-4,
            'warmup_steps': 200,
            'cosine_decay': 0.10,
            'weight_decay': 0.0,
        },
        'adamw': {
            'lr': 1e-4,
            'warmup_steps': 200,
            'cosine_decay': 0.10,
            'weight_decay': 0.0,
        },
        'soap+ssbroyden': {
            'beta1': 0.95,
            'beta2': 0.95,
            'lr': 1e-3,
            'warmup_steps': 200,
            'cosine_decay': 0.0,
            'weight_decay': 0.0,  # SOAP phase only.
            'soap_steps': 0,
            'ssbroyden_lr': 1.0,
            'ssbroyden_tolerance_grad': 1e-10,
            'ssbroyden_max_params': 25_000,
        },
    },
    'seed': 0,
    'device': 'auto',  # CUDA, then MPS for float32, otherwise CPU; or select explicitly.
    'dtype': 'float32',  # The hybrid always runs in float64.
    'log_every': 50,  # 0 disables periodic evaluation; final metrics are always logged.
    'runs_dir': 'runs',
}
