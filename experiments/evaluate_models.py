"""Evaluate trained models and compare with the paper's behavior data.

Rolls out the greedy policies of a run for 200 episodes with the paper's
seed and checks that the true demands, actions and beliefs are identical to
``data/behavior/<run>.npz``. Every run except adjust_p2_iter1 matches (see its notes).

    python experiments/evaluate_models.py --models models            # all runs
    python experiments/evaluate_models.py --models models -r hetero_w0.75
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ideal.dqn import evaluate, load_models  # noqa: E402
from ideal.io import load_behavior, save_behavior  # noqa: E402
from ideal.paper import RUNS, team_of  # noqa: E402


def model_paths(run, models_dir: Path):
    folder, name = run.source.split("/")
    return [models_dir / folder / f"{name}_{i}_{run.checkpoint}.model" for i in run.active_agents]


def check(run, models_dir: Path, out_dir: Path = None):
    data = evaluate(team_of(run, for_eval=True), load_models(model_paths(run, models_dir)))
    if out_dir:
        save_behavior(out_dir / f"{run.key}.npz", data)
    ref = load_behavior(ROOT / "data" / "behavior" / f"{run.key}.npz")
    same = {
        "state": np.array_equal(data["state"], ref["state"]),
        "decision": np.array_equal(data["decision"], ref["decision"][:, run.active_agents]),
        "belief": np.array_equal(data["belief"], ref["belief"]),
    }
    episodes = sum(
        np.array_equal(data["state"][e], ref["state"][e])
        and np.array_equal(data["decision"][e], ref["decision"][e][run.active_agents])
        for e in range(len(ref["state"])))
    return all(same.values()), episodes, same


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", type=Path, default=ROOT / "models", help="directory of the released models")
    parser.add_argument("-r", "--run", nargs="+", choices=list(RUNS), default=list(RUNS))
    parser.add_argument("--out", type=Path, default=None, help="also save the new behavior data here")
    args = parser.parse_args()

    failed = []
    for key in args.run:
        run = RUNS[key]
        ok, episodes, _ = check(run, args.models, args.out)
        known = "" if run.reproducible else "  (known: see the run's notes in ideal/paper.py)"
        print(f"{key:<20} {'identical' if ok else 'DIFFERENT'}  ({episodes}/200 episodes match){known}", flush=True)
        if not ok and run.reproducible:
            failed.append(key)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
