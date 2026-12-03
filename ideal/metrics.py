"""Behavior metrics used by IDEAL and in the paper's tables.

All metrics are computed from behavior data: for each evaluation episode, the
true demand ``state`` (4, H) before each step and the agents' ``decision``
(n_agents, H) with actions 1..6 (5, 6 = idle). Like the paper, metrics look at
the first ``horizon`` = 10 steps.
"""

from typing import Dict, Sequence

import numpy as np

HORIZON = 10
N_TASKS = 4


def applied_capability(decision, team):
    """Capability applied to each task per step, shape (4, steps).

    ``team`` is the [extinguish, rescue] capability of each agent (rows of
    the decision array).
    """
    team = np.asarray(team)
    steps = decision.shape[1]
    applied = np.zeros((N_TASKS, steps))
    for t in range(steps):
        for i, a in enumerate(decision[:, t]):
            if 1 <= a <= N_TASKS:
                applied[a - 1, t] += team[i, (a - 1) % 2]
    return applied


def completion_step(state, horizon=HORIZON):
    """Number of steps until all demands are 0 (None if not within the horizon)."""
    done = np.where((state[:, :horizon] == 0).all(axis=0))[0]
    return int(done[0]) if done.size else None


def reconfigurations(decision, horizon=HORIZON):
    """Task-type changes plus site changes; idling keeps the previous task."""
    d = np.clip(decision[:, :horizon].astype(int) - 1, 0, 4)
    count = 0
    for row in d:
        row = row.copy()
        for t in range(1, len(row)):
            if row[t] == 4:
                row[t] = row[t - 1]
            else:
                count += int(row[t] % 2 != row[t - 1] % 2) + int(row[t] // 2 != row[t - 1] // 2)
    return count


def episode_metrics(state, decision, team, horizon=HORIZON) -> Dict:
    applied = applied_capability(decision[:, :horizon], team)
    d = np.clip(decision[:, :horizon].astype(int) - 1, 0, 4)
    return dict(
        steps=completion_step(state, horizon),
        usage=float(applied.sum()),
        usage_ext=float(applied[[0, 2]].sum()),
        usage_res=float(applied[[1, 3]].sum()),
        idle=int((d == 4).sum()),
        # As in the paper, reconfigurations are counted over the whole episode.
        reconfig=reconfigurations(decision, decision.shape[1]),
    )


def performance(data, team, horizon=HORIZON) -> Dict:
    """Table-1 metrics over all episodes of a behavior data set.

    rho: success rate within the horizon; mu_F, sd_F: steps to complete
    (successful episodes); mu_C, mu_I, mu_S: capability usage, idle decisions
    and reconfigurations (all episodes), with standard deviations.
    """
    rows = [episode_metrics(s, d, team, horizon) for s, d in zip(data["state"], data["decision"])]
    steps = np.array([r["steps"] for r in rows if r["steps"] is not None], dtype=float)
    out = dict(rho=len(steps) / len(rows), mu_F=np.nan, sd_F=np.nan, median_F=np.nan, min_F=None)
    if len(steps):
        out.update(mu_F=steps.mean(), sd_F=steps.std(), median_F=float(np.median(steps)), min_F=int(steps.min()))
    for key, name in [("usage", "C"), ("idle", "I"), ("reconfig", "S")]:
        v = np.array([r[key] for r in rows], dtype=float)
        out[f"mu_{name}"], out[f"sd_{name}"] = v.mean(), v.std()
    for key in ["usage", "usage_ext", "usage_res"]:
        out[f"median_{key}"] = float(np.median([r[key] for r in rows]))
    out["episodes"] = rows
    return out


def agent_utility(data, team, weights=(0.3, 0.7), horizon=HORIZON) -> np.ndarray:
    """U_i = sum_j w^j u_i^j, where u_i^j is agent i's mean capability usage on
    task type j (extinguish, rescue) per episode over the horizon."""
    team = np.asarray(team)
    usage = np.zeros((2, len(team)))
    for d in data["decision"]:
        for i, row in enumerate(d[:, :horizon]):
            for a in row:
                if 1 <= a <= N_TASKS:
                    j = (a - 1) % 2
                    usage[j, i] += team[i, j]
    usage /= len(data["decision"])
    return np.asarray(weights) @ usage


def capability_need(data, team, horizon=HORIZON, rescue_rule="fire_is_1") -> np.ndarray:
    """Capability gap [c_+^ext, c_+^res] of a team (the paper's f_g).

    Requirements: enough extinguishing capability to bring every fire down at
    every step (fire level + 1), and enough rescuing capability to finish a
    rescue task once the fire at its site is at level 1 (``rescue_rule=
    "fire_at_most_2"``: at level 2 or lower, used for one iteration in the
    paper). For each episode, the largest shortfall over steps and tasks of
    each type is taken; the result is the mean over episodes.
    """
    fire_needs, rescue_needs = [], []
    for state, decision in zip(data["state"], data["decision"]):
        s = state[:, :horizon]
        applied = applied_capability(decision[:, :horizon], team)
        need = np.zeros(applied.shape)
        for j in range(N_TASKS):
            for h in range(s.shape[1]):
                if s[j, h] > 0:
                    if j % 2 == 0:
                        need[j, h] = s[j, h] + 1 - applied[j, h]
                    elif (s[j - 1, h] == 1) if rescue_rule == "fire_is_1" else (s[j - 1, h] <= 2):
                        need[j, h] = s[j, h] - applied[j, h]
        fire_needs.append(need[[0, 2]].max())
        rescue_needs.append(need[[1, 3]].max())
    return np.array([np.mean(fire_needs), np.mean(rescue_needs)])


def team_summary(team) -> Dict:
    team = np.asarray(team)
    return dict(size=len(team), total=team.sum(axis=0).tolist(), variance=team.var(axis=0).round(1).tolist())


def table_row(perf: Dict) -> Dict[str, float]:
    keys = ["rho", "mu_F", "sd_F", "mu_C", "sd_C", "mu_I", "sd_I", "mu_S", "sd_S"]
    return {k: perf[k] for k in keys}


def agents_of(data, active: Sequence[int]):
    """Restrict behavior data to the active agents (rows of ``decision``)."""
    return dict(data, decision=data["decision"][:, list(active), :])


# -- Comparison with MATA baselines ----------------------------------------------

def cumulative_demand(state, horizon=30) -> float:
    """J_D: total remaining demand summed over the steps of an episode (true state, no shaping)."""
    return float(np.asarray(state)[:, :horizon].sum())


def over_usage(state, decision, team, horizon=HORIZON):
    """Capability units applied beyond need in the first ``horizon`` steps, and the number of
    (step, task) pairs with over-usage. Beyond need means: fire, more than level + 1; rescue,
    more than the level; any capability on a finished task, or on a rescue while the fire
    at its site is above level 2."""
    team = np.asarray(team)
    s = np.asarray(state).astype(int)
    d = np.asarray(decision).astype(int)
    units = events = 0
    for t in range(min(horizon, s.shape[1])):
        for j in range(N_TASKS):
            applied = int(sum(team[i, j % 2] for i in range(len(team)) if d[i, t] == j + 1))
            if applied == 0:
                continue
            if s[j, t] == 0:
                u = applied
            elif j % 2 == 0:
                u = max(0, applied - s[j, t] - 1)
            elif s[j - 1, t] > 2:
                u = applied
            else:
                u = max(0, applied - s[j, t])
            units += u
            events += int(u > 0)
    return units, events


def baseline_metrics(state, decision, team, horizon=HORIZON) -> Dict:
    """Per-episode metrics of the baseline tables (Table-1 metrics plus J_D and over-usage)."""
    m = episode_metrics(np.asarray(state), np.asarray(decision).astype(int), team, horizon)
    units, events = over_usage(state, decision, team, horizon)
    done = np.where((np.asarray(state) == 0).all(axis=0))[0]
    m.update(J_D=cumulative_demand(state), over=units, over_events=events,
             steps_30=int(done[0]) if done.size else None)
    return m


def summarize(rows) -> Dict:
    """Means and standard deviations of baseline metrics over episodes."""
    steps = np.array([r["steps"] for r in rows if r["steps"] is not None], dtype=float)
    out = dict(n=len(rows), rho_H=len(steps) / len(rows),
               mu_F=steps.mean() if len(steps) else np.nan, sd_F=steps.std() if len(steps) else np.nan)
    for key, name in [("usage", "C"), ("idle", "I"), ("reconfig", "S"), ("J_D", "J"), ("over", "over")]:
        v = np.array([r[key] for r in rows], dtype=float)
        out["J_D" if name == "J" else ("over" if name == "over" else f"mu_{name}")] = v.mean()
        out[f"sd_{name}"] = v.std()
    out["rho_30"] = float(np.mean([r["steps_30"] is not None for r in rows]))
    return out


def bootstrap_ci(x, n=2000, alpha=0.05, seed=0):
    """Percentile bootstrap confidence interval of the mean."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    rng = np.random.default_rng(seed)
    means = [rng.choice(x, x.size, replace=True).mean() for _ in range(n)]
    return tuple(np.quantile(means, [alpha / 2, 1 - alpha / 2]))


def paired_difference(a, b, seed=0):
    """Mean of the paired differences a - b over common episodes, with a bootstrap 95% CI."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return float(np.nanmean(d)), bootstrap_ci(d, seed=seed)
