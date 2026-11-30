"""Recreate the paper's IDEAL figures from the saved data.

    python experiments/make_figures.py            # writes figures/*.png

train_MOR.png        training curves of the heterogeneous team for each omega_r
hetero_beh.png       behavior of the heterogeneous team (omega_r = 0.75), two episodes
selection_stats.png  team selection: capability usage, completion steps, final behavior
adjust_stats.png     team adjustment (both processes): usage, steps, final behavior
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ideal import metrics as M  # noqa: E402
from ideal.io import load_behavior  # noqa: E402
from ideal.paper import RUNS, team_of  # noqa: E402

try:
    import seaborn as sns

    sns.set_theme()
    sns.set_context("paper", font_scale=1.4)
    COLORS = sns.color_palette("tab10")
except ImportError:
    COLORS = plt.rcParams["axes.prop_cycle"].by_key()["color"]

TASK_LABELS = ["Loc1 Fire", "Loc1 Res", "Loc2 Fire", "Loc2 Res", "Loc1 Idle", "Loc2 Idle"]


def data_of(key):
    run = RUNS[key]
    return run, M.agents_of(load_behavior(ROOT / "data" / "behavior" / f"{key}.npz"), run.active_agents)


def moving(x, n=50):
    x = np.asarray(x)
    mu = np.array([x[i - n:i].mean() for i in range(n, len(x))])
    sd = np.array([x[i - n:i].std() for i in range(n, len(x))])
    return np.arange(n, len(x)), mu, sd


def train_mor(out):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for c, w in enumerate([0.0, 0.5, 0.75, 1.0, 2.0, 3.0]):
        hist = np.load(ROOT / "data" / "training" / f"hetero_w{w}_reward_hist.npy")
        x, mu, sd = moving(hist)
        ax.plot(x, mu, color=COLORS[c], label=rf"$\omega_r={w}$")
        ax.fill_between(x, mu - sd, mu + sd, color=COLORS[c], alpha=0.25)
    ax.set_xlabel("Episodes")
    ax.set_ylabel("Average agent reward")
    ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(out / "train_MOR.png", dpi=200)


def behavior(ax_row, data, team, episode, steps):
    """One panel per agent: demand levels (blue), applied capability (red), the agent's actions (black)."""
    state = data["state"][episode][:, :steps]
    decision = data["decision"][episode][:, :steps].astype(int) - 1
    applied = np.zeros((6, steps))
    applied[:4] = M.applied_capability(decision + 1, team)
    grid = np.vstack((state, np.zeros((2, steps))))
    for i, ax in enumerate(ax_row):
        ax.matshow(grid, cmap=plt.cm.Blues, vmin=0, vmax=4)
        for (y, x), c in np.ndenumerate(applied):
            if c:
                ax.text(x, y, int(c), ha="center", va="center", color="orangered", weight="bold")
        ax.plot(decision[i], color="k")
        ax.set_title(f"Agent {i + 1} {team[i]}", fontsize=10)
        ax.set_xticks(range(steps))
        ax.set_xticklabels(range(1, steps + 1), fontsize=8)
        ax.set_yticks(range(6))
        ax.set_yticklabels(TASK_LABELS if i == 0 else [], fontsize=9)
        ax.grid(False)


def hetero_beh(out):
    run, data = data_of("hetero_w0.75")
    team = team_of(run)
    fig, axes = plt.subplots(2, len(team), figsize=(3.2 * len(team), 6.5))
    for row, (episode, title) in enumerate([(19, "(a) optimistic"), (64, "(b) pessimistic")]):
        behavior(axes[row], data, team, episode - 1, 10)
        axes[row][0].set_ylabel(title)
    fig.tight_layout()
    fig.savefig(out / "hetero_beh.png", dpi=200)


def stats(ax_usage, ax_steps, keys, labels):
    usage, steps, ext, res = [], [], [], []
    for key in keys:
        run, data = data_of(key)
        perf = M.performance(data, team_of(run, for_eval=True))
        rows = perf["episodes"]
        usage.append([r["usage"] for r in rows])
        steps.append([r["steps"] for r in rows if r["steps"] is not None])
        ext.append(perf["median_usage_ext"])
        res.append(perf["median_usage_res"])
    x = np.arange(1, len(keys) + 1)
    ax_usage.bar(x - 0.17, ext, 0.3, color="darkorange", label=r"$U^{ext}$")
    ax_usage.bar(x + 0.17, res, 0.3, color="sienna", label=r"$U^{res}$")
    v = ax_usage.violinplot(usage, positions=x, showmedians=True)
    for b in v["bodies"]:
        b.set_facecolor("salmon")
        b.set_alpha(0.5)
    ax_usage.plot(x, [np.median(u) for u in usage], "o-", color="firebrick", label=r"$U^{tot}$")
    ax_usage.set_ylabel("Capability usage")
    ax_usage.legend(ncol=3, fontsize=9)
    v = ax_steps.violinplot(steps, positions=x, showmedians=True)
    for b in v["bodies"]:
        b.set_facecolor("skyblue")
        b.set_alpha(0.5)
    ax_steps.plot(x, [np.median(s) for s in steps], "o-", color="darkblue")
    ax_steps.set_ylabel("Steps of completion")
    ax_steps.set_ylim(3, 11)
    for ax in (ax_usage, ax_steps):
        ax.set_xticks(x)
        ax.set_xticklabels(labels)


def selection_stats(out):
    keys = [f"selection_iter{i}" for i in range(1, 8)]
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(3, 6)
    stats(fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, :]), keys, [f"Iter{i}" for i in range(1, 8)])
    run, data = data_of("selection_iter6")
    behavior([fig.add_subplot(gs[2, i]) for i in range(6)], data, team_of(run), 19 - 1, 10)
    fig.tight_layout()
    fig.savefig(out / "selection_stats.png", dpi=200)


def adjust_stats(out):
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(3, 16)
    p1 = ["adjust_init"] + [f"adjust_p1_iter{i}" for i in range(1, 5)]
    p2 = ["adjust_init"] + [f"adjust_p2_iter{i}" for i in range(1, 4)]
    stats(fig.add_subplot(gs[0, :8]), fig.add_subplot(gs[1, :8]), p1, ["Init"] + [f"Iter{i}" for i in range(1, 5)])
    stats(fig.add_subplot(gs[0, 8:]), fig.add_subplot(gs[1, 8:]), p2, ["Init"] + [f"Iter{i}" for i in range(1, 4)])
    for start, key in [(0, "adjust_p1_iter3"), (8, "adjust_p2_iter2")]:
        run, data = data_of(key)
        team = team_of(run, for_eval=True)
        behavior([fig.add_subplot(gs[2, start + i]) for i in range(len(team))], data, team, 19 - 1, 8)
    fig.text(0.25, 0.99, "(a) Regular penalties", ha="center", va="top", weight="bold")
    fig.text(0.75, 0.99, "(b) Modified penalties", ha="center", va="top", weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out / "adjust_stats.png", dpi=200)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for make, name in [(train_mor, "train_MOR"), (hetero_beh, "hetero_beh"),
                       (selection_stats, "selection_stats"), (adjust_stats, "adjust_stats")]:
        make(args.out)
        print(f"saved {args.out / name}.png")


if __name__ == "__main__":
    main()
