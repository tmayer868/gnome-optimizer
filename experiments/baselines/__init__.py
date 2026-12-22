"""Baselines for Gnome benchmarks.

SOAP and dense ENGD. AdamW comes from ``torch.optim``
and is not re-exported. SOAP warm-start and SS-Broyden refinement helpers live
in ``experiments.baselines.ssbroyden``; Scimba is loaded only when requested.
"""

from experiments.baselines.soap import SOAP
from experiments.baselines.engd import ENGD

__all__ = ["SOAP", "ENGD"]
