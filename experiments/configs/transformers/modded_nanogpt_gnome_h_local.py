"""Small FineWeb GNOME-H run on Apple Silicon. Shared settings for SOAP-H."""

from experiments.configs.transformers.modded_nanogpt_gnome_h import CONFIG as GNOME_H

SEQ_LEN = 128
BATCH_TOKENS = 256 * SEQ_LEN

CONFIG = {
    **GNOME_H,
    'preset': 'dev',
    'device': 'mps',
    'dtype': 'float32',
    'compile': False,
    'vocab_size': 50304,
    'n_layer': 6,
    'n_embd': 384,
    'head_dim': 128,
    'seq_len': SEQ_LEN,
    'batch_tokens': BATCH_TOKENS,
    'microbatch_size': 8,
    'coordinate_clip_limit': 0.15,
    'val_tokens': 20 * BATCH_TOKENS,
}
