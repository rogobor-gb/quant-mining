"""
Commodity cycle regime — 2D classifier (level × trend) and weight mapping.

Quick reference
---------------

+----------------------------+----------------------------------+
| Class / Type               | Role                             |
+============================+==================================+
| CycleClassifier            | 2D regime classifier             |
| RegimeResult               | Immutable classification output  |
| CycleWeights               | Phase → (α, β, γ) mapping        |
+----------------------------+----------------------------------+
"""

from mining_quant.cycle.cycle_classifier import CycleClassifier, RegimeResult
from mining_quant.cycle.cycle_weights import CycleWeights

__all__ = ["CycleClassifier", "CycleWeights", "RegimeResult"]
