"""Fire-and-rescue disaster-relief operation (the paper's MATA-POMDP).

Two sites, each with a fire task and a rescue task (task ids 1..4 are
site-1 fire, site-1 rescue, site-2 fire, site-2 rescue). Demand levels are
0..4 and every task starts at level 4. Each agent has an extinguishing and a
rescuing capability (0..3); sensing and communication are fixed at 3.

At every step each agent picks a task or idles at its current site (actions
5 and 6 are "idle at site 1 / site 2"). The capability applied to a task is
the sum over the agents assigned to it. Fire goes down when the applied
extinguishing capability exceeds the fire level, and rescue progresses only
while the fire at the same site is low. Agents observe the tasks they work
on, share their observations, and keep one centralized belief over demand
levels that is updated with Bayes' rule.

The transition, observation and belief code is the code that produced the
paper's results, so a seeded evaluation with the released models reproduces
the paper's behavior data exactly. The reward is parameterized by
:class:`RewardConfig`, which covers every reward variant used in the paper.
"""

from dataclasses import dataclass, replace
from typing import Optional, Sequence

import numpy as np
from scipy.stats import norm

N_TASKS = 4
N_SITES = 2
N_DEMAND_LEVELS = 5
N_CAPA_LEVELS = 6
MAX_EPISODE_STEP = 30
SENSE = COMM = 3


@dataclass(frozen=True)
class RewardConfig:
    """Per-agent reward R = R_D + omega_r * (R_A + R_C) and its variants.

    Attributes:
        weight: omega_r, the weight of the secondary objectives.
        rd_floor: R_D = max(-remaining demand, rd_floor).
        rd_ceiling: If set, R_D = min(rd_ceiling, R_D) (the "modified
            penalties" of the team adjustment Process-2 use -4).
        over_usage_penalty: Coefficient c of the -c * omega_r penalty when the
            applied capability exceeds the believed demand by 2 or more.
        allowable_penalty: Coefficient of the -2 * omega_r penalty for other
            allowable over-usage and unneeded fire-fighting.
        reconfig_penalty: Coefficient of the -c * omega_r penalty for moving
            to the other site.
        idle_capability_penalty: If True, an agent also pays for carrying its
            unused capability (its other capability / 20 or / 10), as in the
            team selection runs.
        prohibitive_penalty: Penalty for unnecessary actions (working on a
            finished task, on a task it has no capability for, or rescuing
            while the fire is above level 2).
        enabled: If False, agents only receive R_D (the omega_r = 0 baseline).
    """

    weight: float = 0.75
    rd_floor: float = -8
    rd_ceiling: Optional[float] = None
    over_usage_penalty: float = 10
    allowable_penalty: float = 2
    reconfig_penalty: float = 0.5
    idle_capability_penalty: bool = False
    prohibitive_penalty: float = 50
    enabled: bool = True

    def with_weight(self, weight: float) -> "RewardConfig":
        return replace(self, weight=weight)


def transition_probabilities():
    """Td[(task, applied capability)] -> transition matrix (verbatim logic)."""
    n_levels, n_capa = N_DEMAND_LEVELS, N_CAPA_LEVELS
    Td = {}
    for g in range(N_TASKS):
        if g % 2 == 0:  # fire
            for c in range(n_capa):
                Td[(g, c)] = np.zeros((n_levels, n_levels))
                Td[(g, c)][0][0] = 1
                for s in range(1, n_levels):
                    if c == s:
                        Td[(g, c)][s][s] = 1.0
                        if s + 1 != n_levels:
                            Td[(g, c)][s][s + 1] = 0.0
                    if c < s:
                        Td[(g, c)][s][s] = 0.9
                        if s + 1 == n_levels:
                            Td[(g, c)][s][s] = 1
                        else:
                            Td[(g, c)][s][s + 1] = 0.1
                    if c > s:
                        Td[(g, c)][s][s] = 0.1
                        Td[(g, c)][s][s - 1] = 0.9
        else:  # rescue, conditioned on the fire level at the same site
            for c in range(n_capa):
                Td[(g, c)] = np.zeros((n_levels, n_levels, n_levels))
                for q in range(n_levels):
                    if q < np.ceil(n_levels / 2):
                        clear = np.zeros((n_levels,))
                        clear[0] = 1
                        Td[(g, c)][0, :, q] = clear
                        for i in range(1, n_levels):
                            if c >= i:
                                Td[(g, c)][i, :, q] = clear
                            else:
                                if i - c > 0 and i + 1 - c < n_levels:
                                    Td[(g, c)][i, i - c, q] = 1
                                    Td[(g, c)][i, i - c + 1, q] = 0
                                if c == 0:
                                    Td[(g, c)][-1, -1, q] = 1
                    else:
                        Td[(g, c)][:, :, q] = np.identity(n_levels)
                        Td[(g, c)][-1, -1, q] = 1
    return Td


def observation_probabilities():
    """Od[(task, sense, comm)] -> observation matrix. Observations are exact."""
    return {(g, o, m): np.identity(N_DEMAND_LEVELS)
            for g in range(N_TASKS) for o in range(N_CAPA_LEVELS) for m in range(N_CAPA_LEVELS)}


def reconfiguration_cost_matrix(weight, coef=0.5):
    """Cost of moving between (task-site, idle-site) locations."""
    path = np.ones((N_SITES, N_SITES))
    np.fill_diagonal(path, 0)
    tcm = np.zeros((2 * N_SITES, 2 * N_SITES))
    task = path * coef * weight
    tcm[:N_SITES, :N_SITES] = task
    tcm[-N_SITES:, :N_SITES] = task
    idle = 100 * np.ones((N_SITES, N_SITES))
    np.fill_diagonal(idle, 0)
    tcm[-N_SITES:, -N_SITES:] = idle
    tcm[:N_SITES, -N_SITES:] = idle
    return tcm


def task_to_site(assign):
    """0-based location index of an action (tasks 1..4, idle 5..6)."""
    return (assign - 1) // 2 if assign <= N_TASKS else assign - N_TASKS - 1


def location(assign):
    """1-based location id used in the agents' input (site of a task, or idle site)."""
    return (assign - 1) // 2 + 1 if assign <= N_TASKS else assign - N_SITES


class Agent:
    """Per-agent state: current and previous assignment and the shared belief."""

    BELIEF_SPACE_SIZE = N_TASKS * N_DEMAND_LEVELS
    ACTION_SPACE_SIZE = N_TASKS + N_SITES
    INPUT_SIZE = BELIEF_SPACE_SIZE + 2 * N_SITES  # belief + one-hot previous location

    def __init__(self):
        self.task_level = np.arange(N_DEMAND_LEVELS)
        self.reset_belief()
        self.prev_assign = N_TASKS + 1
        self.assign = N_TASKS + 1

    def reset_belief(self):
        mu = (N_DEMAND_LEVELS - 1) * np.ones((N_TASKS, 1))
        belief = norm.pdf(self.task_level, mu, 1)
        self.belief = belief / np.linalg.norm(belief, ord=1, axis=1, keepdims=True)

    def allowed_actions(self):
        """All tasks, or idling at the agent's current site."""
        if self.assign <= N_TASKS:
            idle = N_TASKS + (self.assign - 1) // 2 + 1
        else:
            idle = self.assign
        return np.append(np.arange(N_TASKS) + 1, idle)


class FireRescueEnv:
    """The operation for a team given as a list of [extinguish, rescue] capabilities."""

    def __init__(self, team: Sequence[Sequence[int]], reward: RewardConfig = RewardConfig()):
        team = np.array(team)
        self.team = [list(map(int, a)) for a in team]
        self.capa = np.hstack((team, 3 * np.ones(team.shape))).T  # (4 capabilities, n_agents)
        self.n_agents = self.capa.shape[1]
        self.n_tasks = N_TASKS
        self.n_sites = N_SITES
        self.n_task_level = N_DEMAND_LEVELS
        self.n_capa_level = N_CAPA_LEVELS
        self.capa_level = np.arange(N_CAPA_LEVELS)
        self.max_episode_step = MAX_EPISODE_STEP
        self.reward = reward
        self.trans_prob = transition_probabilities()
        self.observe_prob = observation_probabilities()
        self.traverse_cost_matrix = reconfiguration_cost_matrix(reward.weight, reward.reconfig_penalty)
        self.agents = [Agent() for _ in range(self.n_agents)]
        self.reset()

    # -- episode --------------------------------------------------------------
    def reset(self):
        """Reset demands to level 4 and the agents to task 1 with a fresh belief."""
        self.episode_step = 0
        self.state = (N_DEMAND_LEVELS - 1) * np.ones((N_TASKS,)).astype(int)
        for agent in self.agents:
            agent.reset_belief()
            agent.prev_assign = N_TASKS + 1
            agent.assign = 1

    def observations(self):
        """Agent inputs: shared belief + one-hot location of the current assignment."""
        locs = np.eye(2 * N_SITES)[[location(a.assign) - 1 for a in self.agents]]
        return [np.append(a.belief.reshape(-1), locs[i]) for i, a in enumerate(self.agents)]

    def capability_state(self, assignment):
        """Capabilities applied to each task, shape (4 capabilities, n_tasks)."""
        alloc = np.zeros((self.n_agents, N_TASKS))
        for i, a in enumerate(assignment):
            if a <= N_TASKS:
                alloc[i, a - 1] = 1
        return np.matmul(self.capa, alloc).astype(int)

    def step(self):
        """Apply the agents' current assignments. Returns the per-agent rewards."""
        self.episode_step += 1
        assignment = np.array([a.assign for a in self.agents])
        observations, capa_state = self._transition(assignment)
        infos = self._broadcast(observations, capa_state)
        belief, rewards = self._belief_update(self.agents[0].belief, assignment, infos)
        for i, agent in enumerate(self.agents):
            agent.belief = belief
            rewards[i] -= self.traverse_cost_matrix[task_to_site(agent.prev_assign), task_to_site(agent.assign)]
        return rewards

    @property
    def done(self):
        return bool(np.all(self.state == 0))

    # -- dynamics (verbatim logic) ----------------------------------------------
    def _transition(self, assignment):
        capa_state = self.capability_state(assignment)
        max_c = max(self.capa_level)
        next_prob = np.zeros((0, N_DEMAND_LEVELS))
        for t in range(N_TASKS):
            if t % 2 == 0:
                p = self.trans_prob[t, min(capa_state[0, t], max_c)][self.state[t], :]
            else:
                p = self.trans_prob[t, min(capa_state[1, t], max_c)][self.state[t], :, self.state[t - 1]]
            next_prob = np.vstack([next_prob, p])
        cum = np.cumsum(next_prob, axis=1)
        r = np.random.uniform(0, 1, [N_TASKS, 1])
        self.state = np.squeeze([np.argwhere(cum[i] > r[i])[0] for i in range(N_TASKS)])

        tasks = np.unique(assignment)
        tasks = np.delete(tasks, np.where(tasks >= N_TASKS + 1))
        z_prob = np.zeros((0, N_DEMAND_LEVELS))
        for task in tasks:
            t = task - 1
            sense = min(capa_state[2, t], max_c)
            comm = min(capa_state[3, t], max_c)
            z_prob = np.vstack([z_prob, self.observe_prob[t, sense, comm][self.state[t], :]])
        z_cum = np.cumsum(z_prob, axis=1)
        r = np.random.uniform(0, 1, [N_TASKS, 1])
        obs = {tasks[i] - 1: np.argwhere(z_cum[i] > r[i])[0][0] for i in range(len(tasks))}
        return obs, capa_state

    def _broadcast(self, observations, capa_state):
        infos = {}
        for agent in self.agents:
            for t in observations:
                if agent.assign - 1 == t:
                    infos[t] = (observations[t], capa_state[t % 2, t], capa_state[2, t], capa_state[3, t])
        return infos

    def _predict(self, belief, t, capability):
        b = np.zeros(N_DEMAND_LEVELS)
        c = min(capability, max(self.capa_level))
        n = N_DEMAND_LEVELS
        if t % 2 == 0:
            for i in range(n):
                for j in range(n):
                    b[j] += self.trans_prob[t, c][i, j] * belief[t, i]
        else:
            for i in range(n):
                for j in range(n):
                    for k in range(n):
                        b[j] += self.trans_prob[t, c][i, j, k] * belief[t, i] * belief[t - 1, k]
        belief[t, :] = b
        return belief

    def _belief_update(self, prev_belief, assignment, infos, belief_thresh=0.9):
        belief = prev_belief.copy()
        cum = np.cumsum(belief, axis=1)
        believed = np.squeeze([np.argwhere(cum[i, :] >= belief_thresh)[0] for i in range(N_TASKS)])
        rewards = self._rewards(believed, assignment, infos)

        for t in range(N_TASKS):
            belief = self._predict(belief, t, infos[t][1] if t in infos else 0)
        return self._observe(belief, infos), rewards

    def _observe(self, belief, infos):
        """Bayes update of the predicted belief with the shared observations."""
        for t, info in infos.items():
            lik = self.observe_prob[t, min(info[2], N_CAPA_LEVELS - 1), min(info[3], N_CAPA_LEVELS - 1)][:, info[0]]
            b = lik * belief[t, :]
            belief[t, :] = b / np.sum(b)
        return belief

    # -- reward -----------------------------------------------------------------
    def _rewards(self, believed, assignment, infos):
        cfg = self.reward
        remaining = np.sum(believed)
        r_d = 0 if remaining == 0 else max(-remaining, cfg.rd_floor)
        if cfg.rd_ceiling is not None and remaining != 0:
            r_d = min(cfg.rd_ceiling, r_d)
        rewards = [r_d] * self.n_agents
        if not cfg.enabled:
            return rewards
        w, big = cfg.weight, cfg.prohibitive_penalty
        for i in range(self.n_agents):
            t = assignment[i] - 1
            if t >= N_TASKS:
                continue
            fire = t % 2 == 0
            other = self.capa[1 - t % 2, i] if cfg.idle_capability_penalty else 0
            if believed[t] == 0 or self.capa[t % 2, i] == 0:
                penalty = big
            else:
                excess = infos[t][1] - believed[t]
                if excess > 1:
                    penalty = cfg.over_usage_penalty * w
                elif excess == 1:
                    penalty = other / 20 if fire else cfg.allowable_penalty * w
                elif excess == 0:
                    if fire:
                        penalty = other / 10
                    else:
                        penalty = other / 20 if believed[t - 1] <= 2 else big
                else:
                    if fire:
                        penalty = cfg.allowable_penalty * w
                    else:
                        penalty = other / 20 if believed[t - 1] <= 2 else big
            rewards[i] -= penalty
        return rewards
