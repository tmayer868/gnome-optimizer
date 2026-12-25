"""GNOME-H on Track 3. Set hyperball=False for the initialization-only control."""

from experiments.configs.transformers.modded_nanogpt import CONFIG as BASE_CONFIG

CONFIG = {
    **BASE_CONFIG,
    'optimizer': 'gnome_hutchinson',
    'initialization': 'soap_h',
    'hyperball': True,
    'hyperball_lr': 0.018,
}
