"""Checks against the paper. Only the last test needs TensorFlow and the released models."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from ideal import metrics as M  # noqa: E402
from ideal.design import DesignConfig, design_step, new_agent  # noqa: E402
from ideal.env import FireRescueEnv, RewardConfig  # noqa: E402
from ideal.io import load_behavior  # noqa: E402
from ideal.paper import HETERO, RUNS, team_of  # noqa: E402


def test_tables_match_paper(capsys):
    import reproduce_tables as T
    T.checks.clear()
    T.table1()
    T.adjustment()
    T.final_teams()
    # One adjustment row (Process-1 Iter3 utility) differs from the published value.
    assert sum(T.checks) == len(T.checks) - 1


def test_heterogeneous_team_metrics():
    data = load_behavior(ROOT / "data" / "behavior" / "hetero_w0.75.npz")
    p = M.performance(data, HETERO)
    assert (round(p["rho"], 3), round(p["mu_F"], 2), round(p["mu_C"], 1)) == (0.97, 5.76, 39.7)


def test_adjustment_heuristics():
    run = RUNS["adjust_init"]
    data = load_behavior(ROOT / "data" / "behavior" / "adjust_init.npz")
    step = design_step(team_of(run), data, DesignConfig())
    assert step.action == "add" and step.team[-1] == [2, 0]
    assert new_agent([0.1, 1.6], 2) == [0, 1]
    assert new_agent([5.0, 2.6], 2) == [2, 2]
    assert new_agent([0.2, 0.3], 2) is None


def test_env_rewards():
    np.random.seed(0)
    env = FireRescueEnv(HETERO, RewardConfig(weight=0.75))
    env.reset()
    rewards = env.step()  # everyone on task 1 at full demand: over-usage
    assert len(rewards) == 5 and all(r < 0 for r in rewards)
    env = FireRescueEnv(HETERO, RewardConfig(weight=0.0, enabled=False))
    env.reset()
    assert len(set(env.step())) == 1  # unshaped: every agent gets R_D only


@pytest.mark.skipif(importlib.util.find_spec("tensorflow") is None or not (ROOT / "models").exists(),
                    reason="needs TensorFlow and the released models in models/")
def test_released_models_reproduce_behavior_data():
    import evaluate_models as E
    ok, episodes, _ = E.check(RUNS["hetero_w0.75"], ROOT / "models")
    assert ok and episodes == 200


@pytest.mark.skipif(importlib.util.find_spec("pulp") is None, reason="needs PuLP and highspy")
def test_milp_baseline_matches_paper():
    import pandas as pd
    from ideal.controllers import MILPController
    from ideal.paper import BASELINE_TEAMS
    from ideal.rollout import make_env, run_episodes

    team = BASELINE_TEAMS["ideal"]
    episodes = run_episodes(make_env(team), MILPController(team), n_episodes=20)
    ref = pd.read_csv(ROOT / "data" / "baselines" / "grid_episodes.csv")
    ref = ref[(ref.team == "ideal") & (ref.ctrl == "milp")].head(20)
    assert [M.cumulative_demand(e["state"]) for e in episodes] == list(ref.J_D)
