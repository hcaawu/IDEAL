"""Controllers that pick every agent's next action from the shared belief.

Used for the comparison with MATA baselines. Every controller sees the same
information: the centralized belief (possibly delayed, see
:mod:`ideal.rollout`) and each agent's current assignment. Actions are 1..4
for the tasks and 5..6 for idling at site 1 / site 2; an agent may idle only
at its current site.
"""

import time

import numpy as np

from .env import N_DEMAND_LEVELS, N_TASKS, location, task_to_site


def belief_point(belief, thresh=0.9):
    """The reward's point estimate: the first level whose cumulative belief reaches ``thresh``."""
    cum = np.cumsum(belief, axis=1)
    return np.array([int(np.argwhere(cum[i] >= thresh)[0][0]) for i in range(belief.shape[0])])


class NumpyQNet:
    """Forward pass of a trained Q-network in float32 NumPy (much faster than Keras for one state)."""

    def __init__(self, keras_model):
        self.W = [w.astype(np.float32) for w in keras_model.get_weights()]

    def __call__(self, x):
        W = self.W
        h = np.maximum(np.asarray(x, dtype=np.float32) @ W[0] + W[1], 0)
        h = np.maximum(h @ W[2] + W[3], 0)
        return h @ W[4] + W[5]


class DQNController:
    """Greedy decentralized DQN policies (one Q-network per agent)."""

    name = "dqn"

    def __init__(self, models):
        self.nets = [NumpyQNet(m) for m in models]

    def reset(self, env):
        pass

    def act(self, env, beliefs):
        locs = np.eye(4)[[location(a.assign) - 1 for a in env.agents]]
        for i, agent in enumerate(env.agents):
            allowed = agent.allowed_actions()
            x = np.append(beliefs[i].reshape(-1), locs[i])
            q = np.asarray(self.nets[i](x[None, :])[0])
            agent.prev_assign = agent.assign
            agent.assign = int(allowed[np.argmax(q[allowed - 1])])


class MILPController:
    """Per-step STRATA-style mixed-integer program (the paper's Eq. in Appendix B).

    At every step, each agent is assigned to a task or to idling so that the
    expected remaining demand after one step is minimal, with small costs for
    over-usage, capability usage and switching sites or tasks. The demand of
    each task is the belief point estimate. Expected remaining demand:

    * fire, demand s > 0: ``s - 0.9 y + 0.1 (1 - w)``, with ``y = 1[applied >= s+1]``
      and ``w = 1[applied >= s]`` (the ``w`` term is dropped at s = 4);
    * rescue, demand s: ``max(0, s - applied)`` if the fire at its site is at
      level 2 or lower, otherwise rescue is blocked.

    No agent is sent to a finished task, to a task it has no capability for,
    or to a rescue while the fire is above level 2. Requires ``pulp`` (and
    ``highspy`` for the default HiGHS solver).
    """

    name = "milp"

    def __init__(self, team, lam_over=0.05, lam_usage=0.002, lam_site=0.02, lam_type=0.01,
                 belief_thresh=0.9, solver="highs", cache=True):
        self.capa = np.asarray(team, dtype=int)
        self.lam = dict(over=lam_over, usage=lam_usage, site=lam_site, type=lam_type)
        self.thresh = belief_thresh
        self.solver = solver
        self.cache = {} if cache else None
        self.n_solves = 0
        self.solve_time = 0.0

    def reset(self, env):
        self.last_task = [None] * env.n_agents  # last task worked on, for the switching cost

    def act(self, env, beliefs):
        s_hat = belief_point(beliefs[0].reshape(N_TASKS, N_DEMAND_LEVELS), self.thresh)
        prev = [a.assign for a in env.agents]
        key = (tuple(s_hat), tuple(prev), tuple(self.last_task))
        if self.cache is not None and key in self.cache:
            actions = self.cache[key]
        else:
            actions = self.solve(s_hat, env.agents, self.last_task)
            if self.cache is not None:
                self.cache[key] = actions
        for i, agent in enumerate(env.agents):
            agent.prev_assign = agent.assign
            agent.assign = int(actions[i])
            if agent.assign <= N_TASKS:
                self.last_task[i] = agent.assign

    def solve(self, s_hat, agents, last_task):
        import pulp

        t0 = time.perf_counter()
        n, lam = len(self.capa), self.lam
        prob = pulp.LpProblem("mata_step", pulp.LpMinimize)
        allowed = {}
        for i in range(n):
            acts = []
            for a in agents[i].allowed_actions():
                a = int(a)
                if a <= N_TASKS:
                    j = a - 1
                    if self.capa[i, j % 2] == 0 or s_hat[j] == 0 or (j % 2 == 1 and s_hat[j - 1] > 2):
                        continue
                acts.append(a)
            allowed[i] = acts
        x = {(i, a): pulp.LpVariable(f"x_{i}_{a}", cat="Binary") for i in range(n) for a in allowed[i]}
        for i in range(n):
            prob += pulp.lpSum(x[i, a] for a in allowed[i]) == 1

        def applied(j):
            return pulp.lpSum(int(self.capa[i, j % 2]) * x[i, j + 1] for i in range(n) if (i, j + 1) in x)

        obj = []
        for j in range(N_TASKS):
            s = int(s_hat[j])
            A = applied(j)
            if j % 2 == 0:  # fire
                if s == 0:
                    continue
                y = pulp.LpVariable(f"y_{j}", cat="Binary")
                prob += (s + 1) * y <= A
                if s < N_DEMAND_LEVELS - 1:
                    w = pulp.LpVariable(f"w_{j}", cat="Binary")
                    prob += s * w <= A
                    obj += [-0.9 * y, -0.1 * w]  # constant terms dropped
                else:
                    obj += [-0.9 * y]
                o = pulp.LpVariable(f"o_{j}", lowBound=0)
                prob += o >= A - (s + 1)
                obj += [lam["over"] * o]
            else:  # rescue
                if s == 0 or s_hat[j - 1] > 2:
                    continue
                r = pulp.LpVariable(f"r_{j}", lowBound=0)
                prob += r >= s - A
                o = pulp.LpVariable(f"o_{j}", lowBound=0)
                prob += o >= A - s
                obj += [r, lam["over"] * o]
            obj += [lam["usage"] * A]
        for i in range(n):
            site = task_to_site(agents[i].assign)
            for a in allowed[i]:
                c = 0.0
                if task_to_site(a) != site:
                    c += lam["site"]
                if a <= N_TASKS and last_task[i] is not None and a != last_task[i]:
                    c += lam["type"]
                if c:
                    obj.append(c * x[i, a])
        prob += pulp.lpSum(obj) if obj else 0
        solver = pulp.HiGHS(msg=False) if self.solver == "highs" else pulp.PULP_CBC_CMD(msg=False)
        status = prob.solve(solver)
        assert pulp.LpStatus[status] == "Optimal", pulp.LpStatus[status]
        actions = [max((x[i, a].value() or 0.0, a) for a in allowed[i])[1] for i in range(n)]
        self.n_solves += 1
        self.solve_time += time.perf_counter() - t0
        return actions
