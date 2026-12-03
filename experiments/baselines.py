"""Comparison with MATA baselines (paper Sec. "Comparison with MATA Baselines" and Appendix B).

Four teams (hand-picked homogeneous and heterogeneous, design-first, IDEAL) under
three controllers (DQN with omega_r = 0, DQN with the shaped reward, and a
per-step STRATA-style MILP), all on the same 200 test episodes.

    python experiments/baselines.py grid          # Table "baseline_grid" and "baseline_full"
    python experiments/baselines.py robustness    # Table "baseline_robust"
    python experiments/baselines.py controls      # IDEAL team from scratch, design-first second seed
    python experiments/baselines.py search        # design-first search over 8,008 teams (~1-2 h, uses all cores)
    python experiments/baselines.py figures       # figures/baseline_*.pdf from data/baselines

Results are written to ``--out`` (default runs/baselines) and compared with the
paper's results in data/baselines. Needs TensorFlow, pandas, PuLP and highspy.
"""

import argparse
import itertools
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ideal import metrics as M  # noqa: E402
from ideal.controllers import DQNController, MILPController  # noqa: E402
from ideal.paper import AGENT_TYPES, BASELINE_POLICIES, BASELINE_TEAMS, RUNS  # noqa: E402
from ideal.rollout import SCREEN_BASE, TEST_BASE, VAL_BASE, make_env, run_episodes  # noqa: E402

TEAMS = ["homo", "hetero", "design_first", "ideal"]
CONTROLLERS = ["dqn_w0", "dqn_shaped", "milp"]
LABELS = {"homo": "Hand-picked homo.", "hetero": "Hand-picked hetero.", "design_first": "Design-first",
          "ideal": "IDEAL team", "dqn_w0": r"DQN, $\omega_r=0$", "dqn_shaped": "DQN, shaped", "milp": "MILP"}
REF = ROOT / "data" / "baselines"
METRICS = ["J_D", "rho_H", "mu_F", "sd_F", "mu_C", "over", "mu_S", "mu_I"]


def controller(team_key, ctrl, run_key=None):
    team = BASELINE_TEAMS[team_key]
    if ctrl == "milp":
        return MILPController(team)
    import tensorflow as tf

    run = RUNS[run_key or BASELINE_POLICIES[team_key, ctrl]]
    folder, name = run.source.split("/")
    paths = [ROOT / "models" / folder / f"{name}_{i}_{run.checkpoint}.model" for i in run.active_agents]
    return DQNController([tf.keras.models.load_model(str(p), compile=False) for p in paths])


def evaluate(team_key, ctrl, run_key=None, n=200, base=TEST_BASE, **degraded):
    team = BASELINE_TEAMS[team_key]
    delay = degraded.pop("delay", 0)
    env = make_env(team, weight=1.0, **degraded)
    episodes = run_episodes(env, controller(team_key, ctrl, run_key), n, base_seed=base, delay=delay)
    return [M.baseline_metrics(e["state"], e["decision"], team) for e in episodes]


def summary_row(rows, **keys):
    s = M.summarize(rows)
    s["J_D_lo"], s["J_D_hi"] = M.bootstrap_ci([r["J_D"] for r in rows])
    return dict(keys, **s)


def compare(new: pd.DataFrame, ref: pd.DataFrame, on, cols=("J_D", "rho_H", "mu_F", "mu_C", "over", "mu_S")):
    merged = new.merge(ref, on=on, suffixes=("", "_paper"))
    same = np.all([np.isclose(merged[c], merged[c + "_paper"], equal_nan=True) for c in cols], axis=0)
    for (_, r), ok in zip(merged.iterrows(), same):
        key = " / ".join(str(r[k]) for k in on)
        print(f"  {key:<45} J_D={r.J_D:6.2f} (paper {r.J_D_paper:6.2f})  {'identical' if ok else 'DIFFERENT'}")
    print(f"{int(same.sum())}/{len(same)} rows identical to the paper's results")
    return bool(same.all())


def cmd_grid(out):
    rows, summ = [], []
    for t in TEAMS:
        for c in CONTROLLERS:
            ep = evaluate(t, c)
            rows += [dict(team=t, ctrl=c, episode=e + 1, **r) for e, r in enumerate(ep)]
            summ.append(summary_row(ep, team=t, ctrl=c))
            print(f"{t:<13} {c:<11} J_D={summ[-1]['J_D']:.2f}", flush=True)
    pd.DataFrame(rows).to_csv(out / "grid_episodes.csv", index=False)
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "grid_summary.csv", index=False)
    compare(summ, pd.read_csv(REF / "grid_summary.csv"), ["team", "ctrl"])
    piv = pd.DataFrame(rows).pivot_table(index="episode", columns=["team", "ctrl"], values="J_D")
    print("\nPaired differences in J_D (95% bootstrap CI):")
    for c in CONTROLLERS:
        for a in ("hetero", "design_first"):
            m, (lo, hi) = M.paired_difference(piv[a, c], piv["ideal", c])
            print(f"  {a} - ideal, {c:<11} {m:+.2f} [{lo:+.2f}, {hi:+.2f}]")


def cmd_robustness(out):
    settings = ([dict(obs_acc=p) for p in (1.0, 0.9, 0.8)] + [dict(delay=d) for d in (1, 2)]
                + [dict(drop=q) for q in (0.2, 0.4)])
    summ = []
    for st in settings:
        for t in ("hetero", "ideal", "design_first"):
            for c in CONTROLLERS:
                full = {"obs_acc": 1.0, "delay": 0, "drop": 0.0, **st}
                summ.append(summary_row(evaluate(t, c, **dict(st)), team=t, ctrl=c, **full))
                print(f"{t:<13} {c:<11} {st} J_D={summ[-1]['J_D']:.2f}", flush=True)
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "robustness.csv", index=False)
    compare(summ, pd.read_csv(REF / "robustness.csv"), ["team", "ctrl", "obs_acc", "delay", "drop"])


def cmd_controls(out):
    cells = [("ideal", "dqn_shaped", None), ("ideal", "dqn_w075_scratch", "ideal_w075_scratch"),
             ("design_first", "dqn_shaped", None), ("design_first", "dqn_shaped_seed7", "df_w075_seed7")]
    summ = []
    for t, c, run in cells:
        ep = evaluate(t, "dqn_shaped" if run is None else c, run)
        summ.append(summary_row(ep, team=t, ctrl=c))
        print(f"{t:<13} {c:<17} J_D={summ[-1]['J_D']:.2f}", flush=True)
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "control_runs.csv", index=False)
    compare(summ, pd.read_csv(REF / "control_runs.csv"), ["team", "ctrl"])


def _score(args):
    team, n, base = args
    env = make_env(team)
    ctl = MILPController(team)
    eps = run_episodes(env, ctl, n, base_seed=base, early_stop=True)
    s = M.summarize([M.baseline_metrics(e["state"], e["decision"], team) for e in eps])
    return dict(capa=team, **{k: float(v) for k, v in s.items()})


def cmd_search(out, n1=20, n2=200, top_k=50, processes=None):
    """Design-first: screen all 6-agent teams on 20 episodes, re-score the best 50 on 200
    validation episodes, rank by (J_D, over-usage, capability usage)."""
    teams = [list(map(list, c)) for c in itertools.combinations_with_replacement(AGENT_TYPES, 6)]
    rank = lambda r: (r["J_D"], r["over"], r["mu_C"])  # noqa: E731
    t0 = time.time()
    with Pool(processes) as pool:
        stage1 = pool.map(_score, [(t, n1, SCREEN_BASE) for t in teams])
    pd.DataFrame(stage1).to_csv(out / "design_search_stage1.csv", index=False)
    result = {}
    for name, ok in [("budget", lambda c: sum(a[0] for a in c) <= 14 and sum(a[1] for a in c) <= 8),
                     ("unconstrained", lambda c: True)]:
        cand = sorted([r for r in stage1 if ok(r["capa"])], key=rank)[:top_k]
        with Pool(processes) as pool:
            stage2 = sorted(pool.map(_score, [(r["capa"], n2, VAL_BASE) for r in cand]), key=rank)
        pd.DataFrame(stage2).to_csv(out / f"design_search_stage2_{name}.csv", index=False)
        result[name] = stage2[0]
        print(f"best ({name}): {stage2[0]['capa']}  J_D={stage2[0]['J_D']:.2f}")
    result["minutes"] = (time.time() - t0) / 60
    (out / "design_first_team.json").write_text(json.dumps(result, indent=1))


def cmd_figures(out):
    import matplotlib.pyplot as plt

    fig_dir = ROOT / "figures"
    fig_dir.mkdir(exist_ok=True)
    summ = pd.read_csv(REF / "grid_summary.csv")
    P = summ.pivot(index="team", columns="ctrl", values="J_D").reindex(index=TEAMS, columns=CONTROLLERS)
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    im = ax.imshow(P.values, cmap="viridis_r")
    ax.set_xticks(range(3))
    ax.set_xticklabels([LABELS[c] for c in CONTROLLERS], rotation=15)
    ax.set_yticks(range(4))
    ax.set_yticklabels([LABELS[t] for t in TEAMS])
    for (i, j), v in np.ndenumerate(P.values):
        ax.text(j, i, f"{v:.1f}", ha="center", va="center", color="w")
    fig.colorbar(im, label=r"$J_D$ (lower is better)")
    fig.tight_layout()
    fig.savefig(fig_dir / "baseline_grid_JD.pdf")

    eps = pd.read_csv(REF / "grid_episodes.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
    for ax, c in zip(axes, CONTROLLERS):
        for t in TEAMS:
            g = eps[(eps.team == t) & (eps.ctrl == c)]
            x = np.sort(g.steps_30.fillna(31))
            ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", label=LABELS[t])
        ax.set_title(LABELS[c])
        ax.set_xlabel("steps to complete")
        ax.set_xlim(3, 12)
    axes[0].set_ylabel("fraction of episodes")
    axes[-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "baseline_completion_ecdf.pdf")

    rob = pd.read_csv(REF / "robustness.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
    base = {"obs_acc": 1.0, "delay": 0, "drop": 0.0}
    for ax, fac in zip(axes, ["obs_acc", "delay", "drop"]):
        for (t, c), g in rob.groupby(["team", "ctrl"]):
            o = [f for f in base if f != fac]
            g = g[(g[o[0]] == base[o[0]]) & (g[o[1]] == base[o[1]])].sort_values(fac)
            ax.plot(g[fac], g.J_D, marker="o", label=f"{t} / {c}")
        ax.set_xlabel(fac)
    axes[0].set_ylabel(r"$J_D$")
    axes[-1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    fig.savefig(fig_dir / "baseline_robustness.pdf")
    print("saved figures/baseline_grid_JD.pdf, baseline_completion_ecdf.pdf, baseline_robustness.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["grid", "robustness", "controls", "search", "figures"])
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "baselines")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    globals()[f"cmd_{args.command}"](args.out)


if __name__ == "__main__":
    main()
