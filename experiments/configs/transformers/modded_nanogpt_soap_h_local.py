"""Track 3 #27 SOAP-H on the same local FineWeb model as GNOME-H."""

from experiments.configs.transformers.modded_nanogpt_gnome_h_local import CONFIG as LOCAL

CONFIG = {
    **LOCAL,
    'optimizer': 'soap_h',
    'beta1': 0.95,  # Momentum in parameter coordinates.
    'beta2': 0.90,  # One EMA for the diagonal and both matrix factors.
    'shampoo_beta': 0.90,
    'eps': 1e-8,
    'precondition_frequency': 1,
    'trust_region_decay_steps': 0,
    'trust_region_max': None,
    'trust_region_min': None,
    'trust_region': 0.0,
    'coordinate_clip': False,
    'coordinate_clip_limit': 1.0,
}
