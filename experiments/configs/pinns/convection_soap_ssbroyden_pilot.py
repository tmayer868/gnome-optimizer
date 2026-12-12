"""Small integration pilot; not a tuned benchmark configuration."""
from copy import deepcopy
from experiments.configs.pinns.convection_pinn import CONFIG as BASE_CONFIG

CONFIG = deepcopy(BASE_CONFIG)
CONFIG.update(
    optimizer="soap+ssbroyden", seed=0, hidden=20, depth=4, steps=1000,
    n_pde=1024, n_ic=128, n_bc=128, log_every=100,
)
CONFIG["optimizers"]["soap+ssbroyden"]["soap_steps"] = 500
