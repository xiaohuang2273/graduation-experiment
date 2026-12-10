"""Formal Chapter 3 deployment experiments.

This package is intentionally separate from :mod:`exp_sim.ablation`, which is
kept as the pre-calibration prototype used to test the experiment plumbing.
"""

from .model import FormalScenario, FormalStaticConfig, FormalStaticSolution
from .solver import solve_pa_mip

__all__ = [
    "FormalScenario",
    "FormalStaticConfig",
    "FormalStaticSolution",
    "solve_pa_mip",
]
