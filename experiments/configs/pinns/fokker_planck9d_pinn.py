"""Settings for experiments.pinns.fokker_planck9d_pinn; edit CONFIG, then run the module.

Nine spatial dimensions plus time. Inputs are (t, x1, ..., x9), with t in
[0, 1] and each x_i in [-5, 5]. Dangel et al. (2024), logarithmic
Fokker–Planck experiment: q_t = 9/2 + (1/2) ∇q·x + ||∇q||^2 + Δq, with q
the log-density of Normal(0, v(t) I), v(t) = exp(-t) + 2(1 - exp(-t)).
The loss is the PDE residual and the initial condition. The cube has no
boundary condition. Batch counts match the paper. The uniform tanh MLP and
the step budget are local defaults, not the paper's 118,145-parameter
network or its 6,000-second K-FAC protocol.
"""

CONFIG = {
    'optimizer': 'gnome',  # 'adamw', 'soap', 'gnome', 'soap+ssbroyden'
    'seed': 0,
    'steps': 100000,
    'n_pde': 3000,
    'n_ic': 1000,  # Initial condition only; resampled each step. No face BC.
    # Local ten-input tanh MLP; depth counts all linear layers.
    'hidden': 128,
    'depth': 8,
    'dtype': 'float32',  # 'float64' falls back to CPU on MPS.
    # Fixed uniform points on [0, 1] x [-5, 5]^9; independent of training RNG.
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
            'cosine_decay': 0.05,
        },
        'gnome': {
            'precondition_frequency': 10,
            'shampoo_beta': None,  # follows beta2
            'basis_transport': 'overlap',
            'partition_residuals': False,
            'aux_frac': 0.1,
            'lr': 0.05,
            'trust_region': 0.02,
            'eps': 1e-20,
            'beta1': 0.95,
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
            'soap_steps': 1_000,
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
    'fix_after': None,
}
