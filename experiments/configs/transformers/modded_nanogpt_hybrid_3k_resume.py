"""Resume with the same absolute-step learning rates as a fresh 3k run."""

import os

from experiments.configs.transformers.modded_nanogpt_hybrid_3k import CONFIG as THREE_K

checkpoint = os.environ.get('GNOME_3K_CHECKPOINT')
if not checkpoint:
    raise ValueError('Pass a checkpoint to scripts/run_thunder_hybrid.sh --resume-3k')

CONFIG = {
    **THREE_K,
    'resume_from': checkpoint,
}
