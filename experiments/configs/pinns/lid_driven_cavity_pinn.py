"""Settings for experiments.pinns.lid_driven_cavity_pinn. Edit CONFIG, then run the module.

Steady lid-driven cavity from Wang et al., arXiv:2502.00604, at Re=5000.
The smoothed lid uses C0=50. Architecture, batch sizes, and schedules are
local defaults: the paper trains PirateNet with gradient-norm balancing.
n_bc is the point count on each of the four walls.
weights are [continuity, x-momentum, y-momentum, bc_u, bc_v, pressure gauge].
"""

CONFIG = {
    # Choices: 'adamw', 'soap', 'gnome', 'soap+ssbroyden'.
    'optimizer': 'soap+ssbroyden',
    'seed': 0,
    'steps': 200000,
    # Reynolds number. The paper's Table 3 case is 5000.
    're': 1000.0,
    # Smoothed-lid steepness. 50 matches the paper and is exactly no-slip at the corners.
    'lid_c0': 50.0,
    'n_pde': 4096,
    # Points on each wall (bottom, right, top, left), redrawn every step.
    'n_bc': 256,
    # [continuity, x-momentum, y-momentum, bc_u, bc_v, p(0, 0) = 0].
    'weights': [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    # Local tanh MLP. Depth counts every linear layer, including the output.
    # The paper uses a width-256 PirateNet with four residual blocks.
    'hidden': 56,
    'depth': 6,
    # Reference nodes per side. The first run solves and caches this grid.
    'reference_n': 129,
    # MPS moves float64 training to CPU.
    'dtype': 'float32',
    'diagnostics_every': 0,
    'diagnostics_params': None,
    'log_every': 10,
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
            'lr': 0.1,
            'trust_region': 0.01,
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
            'soap_steps': 0,
            'ssbroyden_lr': 1.0,
            'ssbroyden_tolerance_grad': 1e-10,
        },
    },
    # Input features: 'none', 'periodic', or 'fourier'.
    # Opposite walls stay distinguishable: the period is twice the domain width.
    'embedding': 'none',
    'embed_dim': 32,
    'embed_scale': 1.0,
    'fixed_dataset': False,
    'fix_after': None,
}
