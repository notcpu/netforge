"""
DSNA - Dynamic Self-Organizing Neural Architecture.

An event-driven spiking network with arbitrary directed sparse connectivity,
local synaptic learning (STDP / Hebbian / decay / homeostasis) and structural
plasticity (formation + pruning). See docs/DSNA.md for the design and the
mathematics of every rule.

This is an experimental computational-neuroscience-inspired architecture. It
makes no claim of consciousness or awareness.

Entry points:
  Network                 the simulation engine (network.py)
  default_dsna_cfg()      every tunable, with defaults (config.py)
  train_dsna(run)         netforge training integration (trainer.py)
"""

from .config import default_dsna_cfg, validate_dsna_cfg  # noqa: F401
from .network import Network  # noqa: F401
