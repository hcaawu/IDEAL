"""Run the IDEAL co-design loop end to end from a starting team.

Each iteration trains the team (warm-starting the agents that were kept),
evaluates it on 200 episodes, and applies the composition heuristics until the
composition stops changing or the operation gets slower.

    # team adjustment from the paper's heterogeneous team (about 1-2 h per iteration on a CPU)
    python experiments/run_ideal.py --team "3,1 3,2 2,0 1,1 0,1" --threshold 0.5 --episodes 3000

    # team selection from the 22-agent pool, removal only
    python experiments/run_ideal.py --pool --no-add --threshold 1.0 --episodes 2000

    # quick smoke test
    python experiments/run_ideal.py --team "3,1 3,2 2,0 1,1 0,1" --episodes 200 --eval-episodes 20 --max-iterations 2
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ideal.design import DesignConfig, history_table, run_ideal  # noqa: E402
from ideal.dqn import evaluate, load_models, train  # noqa: E402
from ideal.env import RewardConfig  # noqa: E402
from ideal.paper import POOL  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--team", type=str, help='agents as "ext,res ext,res ..."')
    parser.add_argument("--pool", action="store_true", help="start from the paper's 22-agent pool")
    parser.add_argument("--weight", type=float, default=0.75, help="omega_r")
    parser.add_argument("--episodes", type=int, default=3000, help="training episodes per iteration")
    parser.add_argument("--eval-episodes", type=int, default=200)
    parser.add_argument("--threshold", type=float, default=0.5, help="utility threshold zeta_U")
    parser.add_argument("--utility-weights", type=float, nargs=2, default=(0.3, 0.7))
    parser.add_argument("--budget", type=int, default=2, help="max capability of an added agent")
    parser.add_argument("--no-add", action="store_true", help="only remove agents (team selection)")
    parser.add_argument("--max-iterations", type=int, default=8)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "ideal")
    args = parser.parse_args()

    if args.pool:
        team = [list(a) for a in POOL]
    elif args.team:
        team = [[int(v) for v in a.split(",")] for a in args.team.split()]
    else:
        parser.error("give --team or --pool")

    reward = RewardConfig(weight=args.weight)
    cfg = DesignConfig(utility_weights=args.utility_weights, threshold=args.threshold, budget=args.budget,
                       allow_add=not args.no_add)

    def learn(it, team, init_models):
        out = args.out / f"iter{it}"
        train(team, reward, args.episodes, out, f"iter{it}", init_models=init_models)
        return [str(out / f"iter{it}_{i}_final.model") for i in range(len(team))]

    def evaluate_team(team, models):
        return evaluate(team, load_models(models), episodes=args.eval_episodes)

    result = run_ideal(team, learn, evaluate_team, cfg, max_iterations=args.max_iterations)
    table = history_table(result)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "history.json").write_text(json.dumps(dict(selected_iteration=result["selected"],
                                                           team=result["team"], history=table), indent=2))
    print(f"selected team (iteration {result['selected']}): {result['team']}")


if __name__ == "__main__":
    main()
