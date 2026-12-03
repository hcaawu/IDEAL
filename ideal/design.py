"""Composition Design: the heuristics of IDEAL and the co-design loop.

IDEAL alternates Behavior Learning (train the team, evaluate its behavior)
with Composition Design:

* Remove an agent whose utility U_i is at or below the threshold zeta_U.
* Otherwise, add an agent built from the team's capability gap
  [c_+^ext, c_+^res], limited by a resource budget (the paper's f_b).
* If there is nothing to remove or add, try removing the agent with the lowest
  utility.
* Stop when the composition no longer changes, or when the latest change made
  the operation slower: the median number of steps to complete all tasks
  increased (the previous team is returned).

All thresholds and weights are in :class:`DesignConfig`; nothing else in the
loop needs domain knowledge.
"""

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from . import metrics


@dataclass
class DesignConfig:
    """Settings of the composition heuristics.

    Attributes:
        utility_weights: (w^ext, w^res) used in U_i.
        threshold: zeta_U; agents with U_i <= threshold are removed.
        budget: Maximum capability level of an added agent (f_b).
        allow_add: Whether agents may be added (False for team selection).
        try_remove_least: Try removing the lowest-utility agent when nothing
            else changes.
        rescue_rule: Requirement used for the rescue capability gap
            (see :func:`ideal.metrics.capability_need`).
        max_slowdown: Stop if the median number of steps to complete all
            tasks grows by more than this. The paper stops on any increase (0).
    """

    utility_weights: Sequence[float] = (0.3, 0.7)
    threshold: float = 0.5
    budget: int = 2
    allow_add: bool = True
    try_remove_least: bool = True
    rescue_rule: str = "fire_is_1"
    max_slowdown: float = 0.0


@dataclass
class DesignStep:
    action: str  # "remove", "add", "remove_least" or "none"
    team: List[List[int]]  # proposed next team
    kept: List[int]  # indices of the current agents in the next team
    utility: List[float]
    need: List[float]
    detail: str = ""


def new_agent(need, budget) -> Optional[List[int]]:
    """f_b: an agent with capability floor(need) per attribute, capped at ``budget``."""
    agent = [int(min(max(math.floor(n), 0), budget)) for n in need]
    return agent if any(agent) else None


def design_step(team, data, cfg: DesignConfig = DesignConfig()) -> DesignStep:
    """One Composition Design step from a team's evaluated behavior."""
    team = [list(a) for a in team]
    utility = metrics.agent_utility(data, team, cfg.utility_weights)
    need = metrics.capability_need(data, team, rescue_rule=cfg.rescue_rule)
    info = dict(utility=utility.round(3).tolist(), need=need.round(2).tolist())

    low = [i for i, u in enumerate(utility) if u <= cfg.threshold]
    if low and len(low) < len(team):
        kept = [i for i in range(len(team)) if i not in low]
        return DesignStep("remove", [team[i] for i in kept], kept, **info,
                          detail=f"utility <= {cfg.threshold}: {[team[i] for i in low]}")
    if cfg.allow_add:
        agent = new_agent(need, cfg.budget)
        if agent is not None:
            return DesignStep("add", team + [agent], list(range(len(team))), **info, detail=f"add {agent}")
    if cfg.try_remove_least and len(team) > 1:
        i = int(np.argmin(utility))
        kept = [j for j in range(len(team)) if j != i]
        return DesignStep("remove_least", [team[j] for j in kept], kept, **info,
                          detail=f"remove lowest-utility agent {team[i]}")
    return DesignStep("none", team, list(range(len(team))), **info)


def slower(perf, previous, cfg: DesignConfig) -> bool:
    """The paper's stopping rule: the median completion steps increased."""
    # A team that never completes within the horizon counts as taking the whole horizon.
    steps, prev_steps = (np.nan_to_num(p["median_F"], nan=metrics.HORIZON) for p in (perf, previous))
    return steps - prev_steps > cfg.max_slowdown


@dataclass
class Iteration:
    team: List[List[int]]
    performance: Dict
    step: DesignStep
    models: List[str]


def run_ideal(team, learn: Callable, evaluate: Callable, cfg: DesignConfig = DesignConfig(),
              max_iterations: int = 10, log=print) -> Dict:
    """Run the IDEAL co-design loop.

    Args:
        team: Initial composition, a list of [extinguish, rescue].
        learn: ``learn(iteration, team, init_models) -> models`` trains the team
            (warm-starting each agent from ``init_models[i]`` when not None)
            and returns one model path per agent.
        evaluate: ``evaluate(team, models) -> behavior data`` (see
            :func:`ideal.dqn.evaluate`).
        cfg: Heuristic settings.

    Returns:
        Dict with the selected ``team``, its ``models`` and the ``history`` of
        iterations.
    """
    history: List[Iteration] = []
    init_models: List[Optional[str]] = [None] * len(team)
    for it in range(1, max_iterations + 1):
        models = learn(it, team, init_models)
        data = evaluate(team, models)
        perf = metrics.performance(data, team)
        perf.pop("episodes")
        step = design_step(team, data, cfg)
        log(f"iter {it}: N={len(team)} mu_F={perf['mu_F']:.2f} rho={perf['rho']:.3f} "
            f"min U={min(step.utility):.2f} need={step.need} -> {step.action} {step.detail}")
        if history and slower(perf, history[-1].performance, cfg):
            log(f"stop: iteration {it} is slower than iteration {it - 1}; keeping the previous team")
            history.append(Iteration(team, perf, step, models))
            best = history[-2]
            return dict(team=best.team, models=best.models, history=history, selected=it - 1)
        history.append(Iteration(team, perf, step, models))
        if step.action == "none":
            log("stop: no change in composition")
            break
        init_models = [models[i] for i in step.kept] + [None] * (len(step.team) - len(step.kept))
        team = step.team
    best = history[-1]
    return dict(team=best.team, models=best.models, history=history, selected=len(history))


def history_table(result) -> List[Dict]:
    rows = []
    for i, h in enumerate(result["history"], start=1):
        rows.append(dict(iteration=i, size=len(h.team), team=h.team, mu_F=h.performance["mu_F"],
                         rho=h.performance["rho"], min_utility=min(h.step.utility), need=h.step.need,
                         action=h.step.action, detail=h.step.detail))
    return rows
