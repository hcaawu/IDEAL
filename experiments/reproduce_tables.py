"""Recompute the paper's IDEAL tables from the behavior data and check them.

Prints Table "Performance Evaluation for Two Team Compositions", the team
selection and team adjustment iterations, and the final teams, each next to
the value published in the paper. Needs only NumPy (no TensorFlow).

    python experiments/reproduce_tables.py
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ideal import metrics as M  # noqa: E402
from ideal.design import DesignConfig, design_step, slower  # noqa: E402
from ideal.io import load_behavior  # noqa: E402
from ideal.paper import (ADJUST_THRESHOLD, FINAL_TEAMS, RUNS, SELECTION_THRESHOLDS,  # noqa: E402
                         UTILITY_WEIGHTS, team_of)

# Published values: rho, mu_F (sd), mu_C (sd), mu_I (sd), mu_S (sd).
PAPER_TABLE1 = {
    "homo": {0.0: (0.980, 6.69, 0.87, 80.1, 1.74, 0.68, 1.00, 20.5, 2.99),
             0.5: (0.985, 6.68, 0.90, 47.0, 4.73, 23.1, 2.30, 13.5, 1.15),
             0.75: (0.980, 6.73, 0.84, 44.6, 6.00, 23.6, 3.11, 14.5, 1.58),
             1.0: (0.900, 7.63, 0.73, 46.1, 4.55, 23.0, 2.22, 19.0, 0.43),
             2.0: (0.770, 8.50, 0.50, 46.8, 3.60, 24.0, 1.83, 16.3, 0.84),
             3.0: (0.420, 9.00, 0.00, 47.1, 2.93, 24.5, 1.44, 13.0, 0.99)},
    "hetero": {0.0: (0.995, 5.84, 0.95, 80.8, 3.50, 0.04, 0.33, 16.8, 2.23),
               0.5: (0.995, 5.82, 0.87, 43.3, 5.04, 29.1, 2.29, 14.0, 0.74),
               0.75: (0.970, 5.76, 0.82, 39.7, 4.50, 29.7, 1.68, 12.2, 0.86),
               1.0: (0.955, 6.88, 0.90, 40.0, 4.65, 29.3, 1.92, 15.9, 0.82),
               2.0: (0.890, 7.73, 0.72, 39.7, 3.65, 28.5, 1.55, 17.2, 0.70),
               3.0: (0.360, 9.00, 0.00, 38.9, 2.47, 29.8, 1.07, 12.1, 0.31)},
}
# The paper's homogeneous-team usage was computed with agent 2 listed as [2, 2].
TABLE1_TEAM = {"homo": [[2, 1], [2, 2], [2, 1], [2, 1], [2, 1]]}
PAPER_ADJUST = {  # min utility, need
    "adjust_init": (2.00, (5.0, 0.0)), "adjust_p1_iter1": (1.09, (0.1, 1.6)),
    "adjust_p1_iter2": (1.32, (1.3, 0.0)), "adjust_p1_iter3": (0.70, (0.2, 0.3)),
    "adjust_p1_iter4": (0.69, (5.0, 1.1)), "adjust_p2_iter1": (0.68, (5.0, 2.6)),
    "adjust_p2_iter2": (0.93, (0.1, 0.1)), "adjust_p2_iter3": (0.80, (5.0, 1.8)),
}
PAPER_FINAL = {"Team-1": ([14, 8], [0.6, 0.6], [31, 8], 4), "Team-2": ([12, 7], [1.3, 0.4], [30, 8], 4),
               "Team-3": ([13, 7], [1.0, 0.6], [31, 9], 4)}

checks = []


def data_of(key):
    run = RUNS[key]
    return run, M.agents_of(load_behavior(ROOT / "data" / "behavior" / f"{key}.npz"), run.active_agents)


def mark(ok):
    checks.append(ok)
    return "ok" if ok else "DIFF"


def rounds_to(x, published, decimals):
    return abs(round(x + 1e-9, decimals) - published) < 10 ** -decimals / 2


def table1():
    print("Table: Performance Evaluation for Two Team Compositions (H = 10, 200 episodes)")
    names = ["rho", "mu_F", "sd_F", "mu_C", "sd_C", "mu_I", "sd_I", "mu_S", "sd_S"]
    decimals = [3, 2, 2, 1, 2, 2, 2, 1, 2]
    for team_name, rows in PAPER_TABLE1.items():
        for w, published in rows.items():
            run, data = data_of(f"{team_name}_w{w}")
            perf = M.performance(data, TABLE1_TEAM.get(team_name, team_of(run)))
            vals = [perf[n] for n in names]
            ok = all(rounds_to(v, p, d) or rounds_to(v, p, d - 1) for v, p, d in zip(vals, published, decimals))
            cells = " ".join(f"{v:.{d}f}" for v, d in zip(vals, decimals))
            print(f"  {team_name:<6} w={w:<4} {cells}  [{mark(ok)}]")


def selection():
    print("\nTable: Team Selection iterations (utility threshold applied after each iteration)")
    for it in range(1, 8):
        key = f"selection_iter{it}"
        run, data = data_of(key)
        team = team_of(run)
        perf = M.performance(data, team)
        thr = SELECTION_THRESHOLDS[key]
        line = (f"  Iter{it} N={len(team):<2} E_tr={run.episodes} w={run.reward.weight} "
                f"mu_F={perf['mu_F']:.2f} median usage [{perf['median_usage_ext']:.0f}, {perf['median_usage_res']:.0f}]")
        if thr is not None and f"selection_iter{it + 1}" in RUNS:
            step = design_step(team, data, DesignConfig(utility_weights=UTILITY_WEIGHTS, threshold=thr,
                                                        allow_add=False, try_remove_least=False))
            proposed = [run.active_agents[i] for i in step.kept]
            actual = RUNS[f"selection_iter{it + 1}"].active_agents
            same = proposed == actual
            note = "" if same else (f"  (rule keeps {[run.team[i] for i in sorted(set(proposed) - set(actual))]}, "
                                    f"paper kept {[run.team[i] for i in sorted(set(actual) - set(proposed))]})")
            line += f" zeta_U={thr}: next team {'matches' if same else 'differs'}{note}"
        print(line)


def adjustment():
    print("\nTable: Team Adjustment iterations (zeta_U = 0.5, budget 2)")
    for key, (u_pub, need_pub) in PAPER_ADJUST.items():
        run, data = data_of(key)
        team = team_of(run, for_eval=True)
        rule = "fire_at_most_2" if key == "adjust_p1_iter4" else "fire_is_1"
        cfg = DesignConfig(utility_weights=UTILITY_WEIGHTS, threshold=ADJUST_THRESHOLD, rescue_rule=rule)
        step = design_step(team, data, cfg)
        u, need = min(step.utility), step.need
        ok = rounds_to(u, u_pub, 2) and all(rounds_to(n, p, 1) for n, p in zip(need, need_pub))
        print(f"  {key:<16} N={len(team)} min U={u:.3f} (paper {u_pub:.2f}) need={np.round(need, 1).tolist()} "
              f"(paper {list(need_pub)}) -> {step.action} {step.detail}  [{mark(ok)}]")


def final_teams():
    print("\nTable: Final Team Compositions")
    for name, key in FINAL_TEAMS.items():
        run, data = data_of(key)
        team = team_of(run, for_eval=True)
        perf = M.performance(data, team)
        s = M.team_summary(team)
        total_pub, var_pub, usage_pub, steps_pub = PAPER_FINAL[name]
        var = np.asarray(team).var(axis=0)
        usage = [perf["median_usage_ext"], perf["median_usage_res"]]
        ok = (s["total"] == total_pub and all(abs(v - p) <= 0.05 + 1e-9 for v, p in zip(var, var_pub))
              and usage == usage_pub and perf["min_F"] == steps_pub)
        print(f"  {name} N={s['size']} total={s['total']} variance={np.round(var, 2).tolist()} "
              f"median usage={usage} min steps={perf['min_F']}  [{mark(ok)}]")


def stopping():
    print("\nStopping rule: stop when the median completion steps increase (paper stops after the last iteration)")
    for name, keys in [("selection", [f"selection_iter{i}" for i in range(1, 8)]),
                       ("adjustment P1", ["adjust_init"] + [f"adjust_p1_iter{i}" for i in range(1, 5)]),
                       ("adjustment P2", ["adjust_init"] + [f"adjust_p2_iter{i}" for i in range(1, 4)])]:
        perfs = []
        for key in keys:
            run, data = data_of(key)
            perfs.append(M.performance(data, team_of(run, for_eval=True)))
        stops = [slower(perfs[i], perfs[i - 1], DesignConfig()) for i in range(1, len(perfs))]
        ok = stops == [False] * (len(stops) - 1) + [True]
        print(f"  {name:<14} median steps {[p['median_F'] for p in perfs]} -> stops at the last iteration  [{mark(ok)}]")


if __name__ == "__main__":
    table1()
    selection()
    adjustment()
    final_teams()
    stopping()
    print(f"\n{sum(checks)}/{len(checks)} table rows match the paper.")
