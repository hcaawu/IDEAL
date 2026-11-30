"""Reading and writing behavior data."""

import csv
from pathlib import Path

import numpy as np

N_TASKS = 4


def read_behavior_csv(path, n_agents, n_steps=30):
    """Read behavior data written by the original evaluation code.

    Each episode is a header row ``<episodes> <episode>`` followed by one row
    per step: true demands (4), each agent's most likely demand levels
    (4 x n_agents), a separator (100) and each agent's action (n_agents).
    """
    with open(path, newline="") as f:
        rows = [[int(float(v)) for v in r[0].split(" ")] for r in csv.reader(f)]
    states, decisions, beliefs = [], [], []
    for k in range(0, len(rows), n_steps + 1):
        body = np.array(rows[k + 1:k + 1 + n_steps])
        states.append(body[:, :N_TASKS].T)
        decisions.append(body[:, -n_agents:].T)
        b = body[:, N_TASKS:N_TASKS * (n_agents + 1)].T.reshape(n_agents, N_TASKS, n_steps)
        beliefs.append(b)
    beliefs = np.array(beliefs)
    return dict(state=np.array(states, dtype=np.int8), decision=np.array(decisions, dtype=np.int8),
                belief=beliefs[:, 0].astype(np.int8), belief_all=beliefs)


def save_behavior(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: data[k] for k in ("state", "decision", "belief")})


def load_behavior(path):
    with np.load(path) as f:
        return {k: f[k] for k in f.files}
