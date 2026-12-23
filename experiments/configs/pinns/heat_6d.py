"""Settings for experiments.pinns.heat_6d; edit CONFIG, then run the module.

Five spatial dimensions in the unit ball plus time in [0,1].
Inputs: (t, x1, x2, x3, x4, x5).
u_t - (1/5) Laplacian(u) = -(1/5) ||x||² exp(||x||²/2+t).
Initial value exp(||x||²/2); outward Neumann flux exp(1/2+t).
Analytic solution exp(||x||²/2+t). Defaults follow the Heat 5D template.
"""

CONFIG = {
    'optimizer': 'gnome',  # 'adamw', 'soap', 'gnome', 'soap+ssbroyden'
    'seed': 0,
    'steps': 100000,
    # Freeze the main PDE/IC/BC batch after N resampled steps, for any optimizer.
    # None keeps resampling; 0 fixes it from the start. Requires 0 <= N < steps.
    # Gnome then draws fresh auxiliary subsets.
    'fix_after': None,
    'n_pde': 3000,
    'n_ic': 100,
    'n_bc': 100,  # Total on the unit sphere; resampled until fix_after.
    # Local six-input tanh MLP; depth counts all linear layers.
    'hidden': 76,
    'depth': 8,
    'dtype': 'float64',  # 'float64' falls back to CPU on MPS.
    # Fixed uniform time/ball-volume points for relative L2; independent of training RNG.
    'n_eval': 30000,
    'eval_seed': 1234,
    'diagnostics_every': 0,  # Gnome only; 0 disables optimizer diagnostics.
    'diagnostics_params': None,
    'log_every': 100,  # Final metrics are always evaluated, including when 0.
    'runs_dir': 'runs',
    'quiet': False,
    'optimizers': {
        'adamw': {
            'lr': 0.001,
            'weight_decay': 1e-08,
            'warmup_steps': 200,
            'cosine_decay': 0.0,
        },
        'soap': {
            'precondition_frequency': 10,
            'shampoo_beta': None,  # follows beta2
            'lr': 0.001,
            'beta1': 0.99,
            'beta2': 0.999,
            'weight_decay': 1e-08,
            'warmup_steps': 200,
            'cosine_decay': 0.0,
        },
        'gnome': {
            'precondition_frequency': 10,
            'shampoo_beta': None,  # follows beta2
            'basis_transport': 'overlap',
            'partition_residuals': False,
            'aux_frac': 0.1,
            'lr': 1e-2,
            'trust_region': 0.03,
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
            'lr': 0.001,
            'beta1': 0.99,
            'beta2': 0.999,
            'weight_decay': 1e-08,
            'warmup_steps': 200,
            'cosine_decay': 0.0,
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
    'fixed_dataset': False,
}
