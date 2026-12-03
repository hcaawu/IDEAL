"""Evaluation episodes for any controller, with common random numbers and degraded observations.

Used for the comparison with MATA baselines. Episode ``e`` is seeded with
``base_seed + e`` (common random numbers), so every team and controller sees
the same random task dynamics in the same episode. The paper's test episodes
use ``base_seed = 10000``, validation 30000 and design-search screening 20000.

Degraded observations (the robustness table), all off by default:

* ``obs_acc``: an observed level is correct with this probability and off by
  one level otherwise; the belief update uses the same noisy model.
* ``delay``: controllers act on the belief from ``delay`` steps earlier.
* ``drop``: each task's observation is lost with this probability per step
  (separate random stream). The belief of that task is then only predicted
  with the transition model and the applied capability, without the Bayes
  update from the observation.
"""

from collections import deque

import numpy as np

from .env import FireRescueEnv, RewardConfig

TEST_BASE, SCREEN_BASE, VAL_BASE = 10_000, 20_000, 30_000


def noisy_observation_prob(acc, n_tasks=4, n_levels=5, n_capa=6):
    """z = s with probability acc, s - 1 or s + 1 otherwise (folded back at the boundaries)."""
    base = np.zeros((n_levels, n_levels))
    for s in range(n_levels):
        base[s, s] += acc
        for z in (s - 1, s + 1):
            if 0 <= z < n_levels:
                base[s, z] += (1 - acc) / 2
            else:
                base[s, s] += (1 - acc) / 2
    return {(g, o, m): base.copy() for g in range(n_tasks) for o in range(n_capa) for m in range(n_capa)}


class DegradedEnv(FireRescueEnv):
    """Adds observation loss and keeps the belief valid when an observation contradicts it."""

    def __init__(self, team, reward=RewardConfig(), drop=0.0):
        super().__init__(team, reward)
        self.drop = drop
        self.drop_rng = np.random.default_rng(0)
        self.dropped = set()

    def _broadcast(self, observations, capa_state):
        # A lost message hides only the observation; the applied capability is known to the agents.
        infos = super()._broadcast(observations, capa_state)
        self.dropped = {t for t in list(infos) if self.drop > 0 and self.drop_rng.random() < self.drop}
        return infos

    def _observe(self, belief, infos):
        for t, info in infos.items():
            if t in self.dropped:
                continue
            lik = self.observe_prob[t, min(info[2], self.n_capa_level - 1), min(info[3], self.n_capa_level - 1)][:, info[0]]
            b = lik * belief[t, :]
            if b.sum() <= 0:  # the belief ruled the observation out: trust the sensor
                b = lik.copy()
            belief[t, :] = b / b.sum()
        return belief


def make_env(team, weight=1.0, obs_acc=1.0, drop=0.0):
    reward = RewardConfig(weight=weight)
    if obs_acc < 1.0 or drop > 0:
        env = DegradedEnv(team, reward, drop=drop)
        if obs_acc < 1.0:
            env.observe_prob = noisy_observation_prob(obs_acc)
        return env
    return FireRescueEnv(team, reward)


def run_episodes(env, controller, n_episodes=200, base_seed=TEST_BASE, delay=0, early_stop=False,
                 gamma=0.95):
    """Roll out a controller; returns one dict per episode with ``state`` (4, 30),
    ``decision`` (n_agents, 30), ``completed`` (step or None) and ``ret`` (the
    training-style discounted mean agent reward, counted until one step after completion)."""
    H = env.max_episode_step
    out = []
    for episode in range(1, n_episodes + 1):
        np.random.seed(base_seed + episode)
        if isinstance(env, DegradedEnv):
            env.drop_rng = np.random.default_rng(base_seed + episode)
        state = np.zeros((4, H))
        decision = np.zeros((env.n_agents, H))
        env.reset()
        controller.reset(env)
        beliefs = deque([[a.belief.copy() for a in env.agents]], maxlen=delay + 1)
        completed, ret, step = None, 0.0, 0
        for step in range(1, H + 1):
            state[:, step - 1] = env.state
            controller.act(env, beliefs[0])
            decision[:, step - 1] = [a.assign for a in env.agents]
            rewards = env.step()
            if completed is None or step <= completed + 1:
                ret += gamma ** step * float(np.mean(rewards))
            beliefs.append([a.belief.copy() for a in env.agents])
            if completed is None and env.done:
                completed = step
            if early_stop and completed is not None:
                break
        out.append(dict(state=state, decision=decision, completed=completed, steps_run=step, ret=ret))
    return out
