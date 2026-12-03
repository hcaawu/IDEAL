"""Every run behind the paper's IDEAL results.

Each run records the team, the reward, how it was trained (episodes, warm
start) and which checkpoint was evaluated for the paper. ``source`` is the run
name in the original experiments; models and behavior data use it as a prefix.

The selection runs use a pool of 22 agents and train only the ``active`` ones;
inactive agents idle at site 1 and have no effect on the operation.
"""

import itertools
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .env import RewardConfig

HOMO = [[2, 1]] * 5
HETERO = [[3, 1], [3, 2], [2, 0], [1, 1], [0, 1]]
# 11 agent types (extinguish 0..3 x rescue 0..2, without [0, 0]), each twice.
AGENT_TYPES = [list(p) for p in itertools.product(range(4), range(3))][1:]
POOL = [t for t in AGENT_TYPES for _ in range(2)]

# Reward variants of the paper's runs.
SHAPED = RewardConfig()  # homo/hetero weight sweep (hetero) and team adjustment
SHAPED_HOMO = RewardConfig(over_usage_penalty=2)
UNSHAPED = RewardConfig(weight=0.0, over_usage_penalty=2, enabled=False)
SELECTION_EARLY = RewardConfig(over_usage_penalty=5, idle_capability_penalty=True)
SELECTION_LATE = RewardConfig(over_usage_penalty=10, idle_capability_penalty=True)
MODIFIED = RewardConfig(rd_ceiling=-4)  # team adjustment Process-2


@dataclass
class Run:
    key: str
    source: str
    team: List[List[int]]
    reward: RewardConfig
    episodes: int
    checkpoint: str  # checkpoint tag evaluated for the paper
    active: Optional[List[int]] = None  # agents that act (default: all)
    warm_start: Optional[Tuple[str, List[int]]] = None  # (run key, agents initialised from it)
    save_window: int = 30
    save_below: int = 12
    group: str = ""
    label: str = ""
    eval_team: Optional[List[List[int]]] = None  # team used when the paper evaluated it, if different
    notes: str = ""
    reproducible: bool = True  # saved checkpoints regenerate the saved behavior data

    @property
    def active_agents(self) -> List[int]:
        return list(range(len(self.team))) if self.active is None else self.active

    def model_files(self) -> List[str]:
        return [f"{self.source}_{i}_{self.checkpoint}.model" for i in self.active_agents]


RUNS: Dict[str, Run] = {}


def _add(run: Run):
    RUNS[run.key] = run


# -- Behavior design: weight sweep (Table "Performance Evaluation", Fig. train_MOR) --
for team_name, team, folder, tags in [
    ("homo", HOMO, "homo", {0.0: "6", 0.5: "6", 0.75: "6", 1.0: "7", 1.5: "8", 2.0: "9", 3.0: "10"}),
    ("hetero", HETERO, "hetero", {0.0: "5", 0.5: "6", 0.75: "5", 1.0: "7", 1.5: "5", 2.0: "7", 3.0: "9"}),
]:
    for w, prefix in [(0.0, "4T"), (0.5, "4Ta"), (0.75, "4Tb1"), (1.0, "4Tb"), (1.5, "4Tc1"), (2.0, "4Tc"), (3.0, "4Td")]:
        base = UNSHAPED if w == 0 else (SHAPED_HOMO if team_name == "homo" else SHAPED)
        _add(Run(key=f"{team_name}_w{w}", source=f"{folder}/{prefix}_6", team=team,
                 reward=base.with_weight(w), episodes=6000, checkpoint=tags[w],
                 group=f"sweep_{team_name}", label=f"omega_r = {w}"))

# -- Team selection: remove agents from a pool of 22 (Table "Team Selection") ------
_SELECTION = [
    # name, active agents, omega_r, episodes, reward, checkpoint, utility threshold applied after
    ("4T_6", list(range(22)), 0.25, 1000, SELECTION_EARLY, "5", 0.5),
    ("4T_6_rm1", [1, 2, 3, 6, 8, 11, 13, 14, 15, 16, 17, 18, 19, 20], 0.25, 1000, SELECTION_EARLY, "4", 0.7),
    ("4T_6_rm1_rm2", [2, 3, 8, 11, 13, 14, 15, 16, 17, 18, 19, 20], 0.5, 1000, SELECTION_EARLY, "4", 1.0),
    ("4T_6_rm1_rm2_rm3", [3, 8, 11, 13, 14, 15, 16, 18, 19, 20], 0.5, 2000, SELECTION_EARLY, "4", 1.0),
    ("4T_6_rm1_rm2_rm3_rm4", [8, 11, 13, 14, 16, 18, 19, 20], 0.5, 2000, SELECTION_EARLY, "4", 1.0),
    ("4T_6_rm1_rm2_rm3_rm4_rm5", [8, 13, 14, 16, 18, 20], 0.75, 2000, SELECTION_LATE, "4", 1.0),
    ("4T_6_rm1_rm2_rm3_rm4_rm5_rm6", [8, 13, 14, 16, 20], 0.75, 1000, SELECTION_LATE, "5", None),
]
SELECTION_THRESHOLDS: Dict[str, Optional[float]] = {}
_prev = None
for it, (name, active, w, ep, reward, tag, thresh) in enumerate(_SELECTION, start=1):
    _add(Run(key=f"selection_iter{it}", source=f"selection/{name}", team=POOL, active=active,
             reward=reward.with_weight(w), episodes=ep, checkpoint=tag,
             warm_start=(_prev[0], _prev[1]) if _prev else None, save_window=20, save_below=8,
             group="selection", label=f"Iter{it}"))
    SELECTION_THRESHOLDS[f"selection_iter{it}"] = thresh
    _prev = (f"selection_iter{it}", active)

# -- Team adjustment: add / remove agents (Table "Team Adjustment") -----------------
_P1 = [HETERO + [[2, 0]], HETERO + [[2, 0], [0, 1]], HETERO + [[2, 0], [0, 1], [1, 1]]]
_add(Run(key="adjust_init", source="adjust/4Tb1_6", team=HETERO, reward=SHAPED, episodes=6000,
         checkpoint="5", group="adjust", label="INIT"))
for it, (name, team, ep, tag, active) in enumerate([
    ("4Tb1_6_adj1", _P1[0], 3000, "5", None),
    ("4Tb1_6_adj1_adj2", _P1[1], 3000, "5", None),
    ("4Tb1_6_adj1_adj2_adj3", _P1[2], 6000, "4", None),
    ("4Tb1_6_adj1_adj2_adj3_adj4", _P1[2], 6000, "6", [0, 1, 2, 3, 4, 5, 7]),
], start=1):
    prev = "adjust_init" if it == 1 else f"adjust_p1_iter{it - 1}"
    _add(Run(key=f"adjust_p1_iter{it}", source=f"adjust/{name}", team=team, reward=SHAPED, episodes=ep,
             checkpoint=tag, active=active, warm_start=(prev, RUNS[prev].active_agents),
             save_window=20, save_below=10, group="adjust_p1", label=f"Iter{it}"))

_P2 = HETERO + [[2, 0], [2, 2]]
for it, (name, team, tag, active, eval_team, notes) in enumerate([
    ("4Tb1_6_adj1c", HETERO + [[2, 2]], "5", None, HETERO + [[2, 0]],
     "Trained with [2, 2] as agent 6, but evaluated for the paper as [2, 0]. The saved checkpoints do "
     "not regenerate the saved behavior data with either composition (they were likely overwritten "
     "after the evaluation), so this run is excluded from the exact-reproduction check."),
    ("4Tb1_6_adj1c_adj2c", _P2, "4", None, None, ""),
    ("4Tb1_6_adj1c_adj2c_adj3c", _P2, "5", [0, 1, 2, 3, 4, 6], None,
     "Removes agent 6 ([2, 0]); the paper's table lists the removed agent as [0, 1]."),
], start=1):
    prev = "adjust_init" if it == 1 else f"adjust_p2_iter{it - 1}"
    _add(Run(key=f"adjust_p2_iter{it}", source=f"adjust/{name}", team=team, reward=MODIFIED, episodes=6000,
             checkpoint=tag, active=active, warm_start=(prev, RUNS[prev].active_agents),
             save_window=20, save_below=10, group="adjust_p2", label=f"Iter{it}", eval_team=eval_team,
             notes=notes, reproducible=it != 1))

# Final teams (Table "Final Team Compositions").
FINAL_TEAMS = {"Team-1": "selection_iter6", "Team-2": "adjust_p1_iter3", "Team-3": "adjust_p2_iter2"}

# Settings of the heuristics used in the paper.
UTILITY_WEIGHTS = (0.3, 0.7)
ADJUST_THRESHOLD = 0.5
ADD_BUDGET = 2


def team_of(run: Run, for_eval: bool = False) -> List[List[int]]:
    """Capabilities of the active agents of a run."""
    team = run.eval_team if (for_eval and run.eval_team) else run.team
    return [team[i] for i in run.active_agents]


# -- Comparison with MATA baselines (Sec. "Comparison with MATA Baselines", Appendix B) --
IDEAL_TEAM = [[1, 2], [2, 1], [2, 2], [3, 0], [3, 1], [3, 2]]  # Team-1, selection Iter6
# Best of the 8,008 six-agent teams of the 11 agent types under the MILP controller.
DESIGN_FIRST = [[1, 2], [1, 2], [1, 2], [1, 2], [3, 0], [3, 0]]
BASELINE_TEAMS = {"homo": HOMO, "hetero": HETERO, "design_first": DESIGN_FIRST, "ideal": IDEAL_TEAM}

# Policies trained for the comparison (6000 episodes from scratch; checkpoint selected on the
# validation episodes). These runs keep the prohibitive -50 penalties also at omega_r = 0
# (RewardConfig(weight=0)), unlike the hand-picked omega_r = 0 runs (UNSHAPED).
for key, team, w, tag, seed, label in [
    ("ideal_w0", IDEAL_TEAM, 0.0, "6", 6, "IDEAL team, omega_r = 0"),
    ("df_w0", DESIGN_FIRST, 0.0, "4", 6, "design-first team, omega_r = 0"),
    ("df_w075", DESIGN_FIRST, 0.75, "9", 6, "design-first team, omega_r = 0.75"),
    ("df_w075_seed7", DESIGN_FIRST, 0.75, "6", 7, "design-first team, omega_r = 0.75, second seed"),
    ("ideal_w075_scratch", IDEAL_TEAM, 0.75, "6", 6, "IDEAL team trained from scratch, omega_r = 0.75"),
]:
    _add(Run(key=key, source=f"baselines/{key}", team=team, reward=SHAPED.with_weight(w), episodes=6000,
             checkpoint=tag, group="baselines", label=label, notes=f"training seed {seed}"))

# Policy of each (team, controller) cell of the baseline grid.
BASELINE_POLICIES = {
    ("homo", "dqn_w0"): "homo_w0.0", ("homo", "dqn_shaped"): "homo_w0.5",
    ("hetero", "dqn_w0"): "hetero_w0.0", ("hetero", "dqn_shaped"): "hetero_w0.75",
    ("design_first", "dqn_w0"): "df_w0", ("design_first", "dqn_shaped"): "df_w075",
    ("ideal", "dqn_w0"): "ideal_w0", ("ideal", "dqn_shaped"): "selection_iter6",
}
