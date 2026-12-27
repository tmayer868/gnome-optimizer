"""49M SOAP-H comparison on the RTX 3070."""

from experiments.configs.transformers.modded_nanogpt_soap_h_local import CONFIG as LOCAL

CONFIG = {
    **LOCAL,
    'device': 'cuda',
    'dtype': 'bfloat16',
    'compile': True,
}
