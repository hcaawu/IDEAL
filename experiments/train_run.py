"""Retrain one of the paper's runs with its original settings.

Warm-started runs (team selection and adjustment iterations) load the
evaluated checkpoint of the previous iteration from ``--models`` for every
agent that existed before; new agents start from scratch.

    python experiments/train_run.py hetero_w0.75 --out runs
    python experiments/train_run.py selection_iter2 --models models --out runs

Training is stochastic and TensorFlow results differ across versions and
hardware, so a retrained run gives similar, not identical, policies. Use
evaluate_models.py with the released models to reproduce the paper exactly.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ideal.dqn import train  # noqa: E402
from ideal.paper import RUNS, team_of  # noqa: E402


def warm_start_paths(run, models_dir: Path):
    if not run.warm_start:
        return None
    prev = RUNS[run.warm_start[0]]
    folder, name = prev.source.split("/")
    return [models_dir / folder / f"{name}_{i}_{prev.checkpoint}.model" if i < len(prev.team) else None
            for i in run.active_agents]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", choices=list(RUNS))
    parser.add_argument("--models", type=Path, default=ROOT / "models", help="released models (for warm starts)")
    parser.add_argument("--out", type=Path, default=ROOT / "runs")
    parser.add_argument("--episodes", type=int, default=None, help="override the paper's number of episodes")
    parser.add_argument("--seed", type=int, default=6)
    args = parser.parse_args()

    run = RUNS[args.run]
    out = args.out / run.key
    result = train(team_of(run), run.reward, args.episodes or run.episodes, out, run.key,
                   init_models=warm_start_paths(run, args.models), seed=args.seed,
                   save_window=run.save_window, save_below=run.save_below)
    (out / "run.json").write_text(json.dumps(dict(run=run.key, team=team_of(run), reward=vars(run.reward),
                                                  episodes=args.episodes or run.episodes, seed=args.seed,
                                                  mean_steps_last_100=sum(result["steps"][-100:]) / 100),
                                             indent=2))
    print(f"saved models to {out}")


if __name__ == "__main__":
    main()
