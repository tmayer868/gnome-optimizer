"""Settings for experiments.pinns.ks_pinn. Edit CONFIG, then run the module.

``regime='regular'`` uses alpha=5, beta=0.5, gamma=0.005 on x in [-1, 1],
with u(0, x)=-sin(pi x). ``regime='chaotic'`` uses alpha=100/16,
beta=100/16**2, gamma=100/16**4 on x in [0, 2*pi], with
u(0, x)=cos(x)*(1+sin(x)). Leave alpha, beta, gamma, x_min, and x_max as
None to take those values from the regime. Set one of them to override it.

t_start and t_end are independent of the coefficients:

* Experiment A: regime regular, t_start=0, t_end in {0.1, 0.25, 0.5, 0.75, 1}.
* Experiment B: regime chaotic, t_start=0, and the same t_end values.
* Experiment C: regime chaotic, t_start=0.5, t_end in {0.6, 0.75, 1}
  (horizons 0.1, 0.25, and 0.5 from the reference state at t=0.5).

The periodic embedding enforces u and its spatial derivatives. The third
weight is the soft periodic penalty and is used only for embedding='none'.
"""

CONFIG = {
    # Choices: 'adamw', 'soap', 'gnome', 'soap+ssbroyden'.
    'optimizer': 'gnome',
    # Choices: 'mlp', 'modified'.
    'arch': 'mlp',
    'seed': 0,
    'steps': 100000,
    'n_pde': 5000,
    'n_ic': 200,
    # Collocation times for the soft periodic penalty. Unused when the
    # embedding already enforces periodicity.
    'n_bc': 200,
    # Weights [PDE, IC, BC]. The BC block averages u, u_x, u_xx, and u_xxx.
    'weights': [.10, 1.0, 1.0],
    # Choices: 'regular', 'chaotic'.
    'regime': 'chaotic',
    # None uses the selected regime. A number overrides that coefficient.
    'alpha': None,
    'beta': None,
    'gamma': None,
    'x_min': None,
    'x_max': None,
    't_start': 0.0,
    't_end': .20,
    # Unique periodic Fourier points, requested ETDRK4 step, and stored frames
    # on [0, t_end]. The solve always starts at physical time 0.
    'reference_modes': 256,
    'reference_dt': 1e-4,
    'reference_n_t': 201,
    'hidden': 128,
    # Affine-layer count.
    'depth': 8,
    # SOAP + SS-Broyden uses float64. MPS falls back to CPU for float64.
    'dtype': 'float32',
    'diagnostics_every': 0,
    'diagnostics_params': None,
    'log_every': 100,
    'runs_dir': 'runs',
    'quiet': False,
    # Write reference, prediction, error, rel_l2(t), and convergence figures.
    'plots': True,
    'optimizers': {
        'adamw': {
            'lr': 0.001,
            'weight_decay': 1e-08,
            'warmup_steps': 200,
            'cosine_decay': 0.0,
        },
        'soap': {
            'precondition_frequency': 20,
            'shampoo_beta': None,  # follows beta2
            'lr': 0.001,
            'beta1': 0.99,
            'beta2': 0.999,
            'weight_decay': 1e-08,
            'warmup_steps': 200,
            'cosine_decay': 0.0,
        },
        'gnome': {
            'precondition_frequency': 20,
            'shampoo_beta': None,  # follows beta2
            'basis_transport': 'overlap',
            'partition_residuals': False,
            'aux_frac': 0.1,
            'lr': 0.01,
            'trust_region': 0.05,
            'eps': 1e-20,
            'beta1': 0.95,
            'beta2': 0.99,
            'weight_decay': 1e-08,
            'warmup_steps': 200,
            'cosine_decay': 0.0,
        },
        'soap+ssbroyden': {
            'precondition_frequency': 20,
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
    # 'periodic' and 'fourier' enforce one spatial period. 'none' adds the BC loss.
    'embedding': 'periodic',
    'embed_dim': 32,
    'embed_scale': 1.0,
    'fixed_dataset': False,
    'fix_after': None,
}
