"""IDEAL: Iterative Design And Learning for multi-agent team co-design.

Modules:
    env      fire-and-rescue operation (MATA-POMDP) and reward variants
    dqn      decentralized Deep Q-learning (Behavior Learning) and evaluation
    metrics  behavior metrics, agent utility and capability gap
    design   composition heuristics and the IDEAL loop
    paper    every run behind the paper's results
"""

from .design import DesignConfig, design_step, run_ideal
from .env import FireRescueEnv, RewardConfig

__all__ = ["DesignConfig", "design_step", "run_ideal", "FireRescueEnv", "RewardConfig"]
__version__ = "1.0.0"
