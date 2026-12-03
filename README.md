# IDEAL: Iterative Design And Learning

Reference implementation of **IDEAL**, the heuristics-based co-design approach for multi-agent team behavior and composition, from the paper

> Haochen Wu, Anirudh Kanchi, Alparslan Emrah Bayrak, Oleg B. Sapunkov, Bogdan I. Epureanu.
> *Multi-Agent Team Co-Design of Behavior and Composition for Operational Requirements.*
> Under review at Autonomous Agents and Multi-Agent Systems (JAAMAS).

The repository contains:

- the disaster-relief (fire and rescue) environment;
- decentralized Deep Q-learning;
- the IDEAL composition heuristics and loop;
- the comparison with MATA baselines (a STRATA-style MILP controller and an exhaustive design-first search);
- the trained models and evaluation data behind every table and figure on IDEAL in the paper, and scripts that reproduce them. The evolutionary algorithm from the same paper, VICE, is in a separate repository: [hcaawu/VICE](https://github.com/hcaawu/VICE).

## What reproduces exactly

| Check | Command | Needs |
|---|---|---|
| Tables (weight sweep, team selection, team adjustment, final teams) from the behavior data | `python experiments/reproduce_tables.py` | NumPy |
| Figures `train_MOR`, `hetero_beh`, `selection_stats`, `adjust_stats` | `python experiments/make_figures.py` | Matplotlib |
| Behavior data of 28 of the 29 runs, regenerated from the released models (200 episodes each, identical states, actions and beliefs) | `python experiments/evaluate_models.py` | TensorFlow 2.9 |
| Baseline tables: J_D grid with confidence intervals and paired differences, behavior metrics, training controls, robustness | `python experiments/baselines.py grid` (also `controls`, `robustness`) | TensorFlow 2.9, PuLP, HiGHS |
| Baseline figures `baseline_grid_JD`, `baseline_completion_ecdf`, `baseline_robustness` | `python experiments/baselines.py figures` | Matplotlib, pandas |

`reproduce_tables.py` also checks that the stopping rule ends each process at the published iteration. It matches the published values for all rows except one, which is explained under [Notes on the paper's runs](#notes-on-the-papers-runs). Retraining from scratch (`train_run.py`, `run_ideal.py`) uses the same settings, but deep RL training is not bit-reproducible across machines and TensorFlow versions. It gives similar, not identical, policies.

## How IDEAL works

IDEAL alternates two modules until the team composition stops improving:

1. **Behavior Learning.** Each agent has its own Q-network over a shared input: the team's centralized belief about task demands, plus the agent's previous location. All agents train at the same time on individual rewards `R = R_D + ω_r (R_A + R_C)`. Here `R_D` penalizes remaining demand (the team objective), `R_A` penalizes reconfiguration, and `R_C` penalizes unnecessary capability usage. After a composition change, training continues from the previous agents' networks (few-shot continual learning).
2. **Composition Design.** The trained team is evaluated on 200 episodes and the following heuristics are applied (`ideal/design.py`):
   - **Remove** agents whose utility `U_i = Σ_j ω^j u_i^j` is at or below a threshold `ζ_U`. Here `u_i^j` is the capability agent `i` applies to task type `j` per episode, over the first 10 steps.
   - Otherwise **add** an agent built from the team's capability gap `[c_+^ext, c_+^res]`. The gap is the shortfall against the operational requirements, averaged over episodes (`f_g`). The new agent's capability is `floor(gap)`, capped at a budget of 2 per attribute (`f_b`).
   - If there is nothing to remove or add, **try removing** the lowest-utility agent.
   - **Stop** when the composition no longer changes, or when the median number of steps to complete all tasks increased. The previous team is then kept.

All weights and thresholds are fields of `DesignConfig`. Reward settings, including every variant used in the paper, are fields of `RewardConfig`.

## The environment

`ideal/env.py` implements the paper's MATA-POMDP. There are two sites, each with a fire task and a rescue task. Demand levels run from 0 to 4 and start at 4. Each agent has an extinguishing and a rescuing capability, from 0 to 3.

At each step an agent picks a task or idles at its current site. Capabilities applied to the same task add up:
- A fire goes down when the applied extinguishing capability exceeds its level.
- Rescue progresses only while the fire at the same site is at level 2 or lower.

Agents share their observations and one belief, which is updated with Bayes' rule. An episode has 30 steps. Metrics use the first 10.

## Comparison with MATA baselines

`experiments/baselines.py` evaluates four teams under three controllers on the same 200 test episodes (common random numbers):

- **Teams:** the hand-picked homogeneous and heterogeneous teams, the design-first team, and the IDEAL team (Team-1).
- **Controllers:** DQN with `ω_r = 0`, DQN with the shaped reward, and `MILPController` (`ideal/controllers.py`). The MILP re-solves a STRATA-style mixed-integer program at every step on the same belief as the DQN agents.

Performance is the cumulative remaining demand `J_D` over 30 steps, computed on the true state.

- **Design-first team.** `search` evaluates all 8,008 six-agent teams of the 11 agent types under the MILP. It screens every team on 20 episodes, then re-scores the best 50 on 200 validation episodes. It picks `[1,2]×4, [3,0]×2`, the same team with or without the IDEAL team's capability budget. The search takes 1–2 hours on 4 cores; its results are in `data/baselines/design_search_*`.
- **Robustness.** Executes the trained controllers with noisy observations (90% or 80% accuracy), observations delayed by 1 or 2 steps, or observations lost with probability 0.2 or 0.4 (`ideal/rollout.py`), without retraining.
- **Controls.** Evaluates the IDEAL team trained from scratch, and the design-first team trained with a second seed.

Episode seeds: test 10,001–10,200, validation 30,001–30,200 (checkpoint and team selection), screening 20,001–20,020.

## Installation

The models were trained and evaluated with Python 3.10 and TensorFlow 2.9.2. Use the same versions to reproduce the behavior data exactly. Keras 3 (TensorFlow 2.16 and later) cannot load these models.

```bash
git clone https://github.com/hcaawu/IDEAL.git
cd IDEAL
conda create -n ideal python=3.10 && conda activate ideal
pip install -r requirements.txt
```

The table and figure scripts only need NumPy, SciPy and Matplotlib. The MILP controller needs PuLP and highspy (included in `requirements.txt`).

## Usage

```bash
python experiments/reproduce_tables.py               # tables, checked against the paper
python experiments/make_figures.py                   # figures/
python experiments/evaluate_models.py                # exact check of every run (about 2 min per run)
python experiments/evaluate_models.py -r hetero_w0.75
python experiments/baselines.py grid                 # baseline grid, checked against data/baselines (~15 min)
python experiments/baselines.py figures
python -m pytest tests                               # quick tests
```

Retrain a run from the paper with its original settings (team, reward variant, episodes, warm start, checkpoint rule):

```bash
python experiments/train_run.py hetero_w0.75
python experiments/train_run.py selection_iter2      # warm-starts from models/selection/...
```

Run the IDEAL loop end to end:

```bash
# team adjustment from the paper's heterogeneous team
python experiments/run_ideal.py --team "3,1 3,2 2,0 1,1 0,1" --threshold 0.5 --episodes 3000
# team selection from the 22-agent pool (remove only)
python experiments/run_ideal.py --pool --no-add --threshold 1.0 --episodes 2000
```

From Python:

```python
from ideal import DesignConfig, RewardConfig, run_ideal
from ideal.dqn import evaluate, load_models, train

reward = RewardConfig(weight=0.75)

def learn(it, team, init_models):
    train(team, reward, episodes=3000, out_dir=f"runs/iter{it}", name=f"iter{it}", init_models=init_models)
    return [f"runs/iter{it}/iter{it}_{i}_final.model" for i in range(len(team))]

result = run_ideal([[3, 1], [3, 2], [2, 0], [1, 1], [0, 1]], learn,
                   lambda team, models: evaluate(team, load_models(models)),
                   DesignConfig(threshold=0.5, budget=2))
print(result["team"])
```

## Repository layout

```
ideal/
  env.py          environment and RewardConfig
  dqn.py          Q-networks, training loop, evaluation
  metrics.py      performance metrics, agent utility, capability gap, J_D and over-usage
  design.py       composition heuristics and the IDEAL loop
  controllers.py  DQN and MILP controllers for the baseline comparison
  rollout.py      evaluation with common random numbers and degraded observations
  paper.py        every run behind the paper (teams, rewards, episodes, checkpoints)
  io.py           behavior data I/O (including the original CSV format)
experiments/      reproduce_tables, make_figures, evaluate_models, baselines, train_run, run_ideal
data/behavior/    evaluation behavior data of every IDEAL run (true demands, actions, beliefs)
data/baselines/   baseline grid, robustness, controls and design-first search results
data/training/    training reward histories
models/           the evaluated checkpoint of every run (Keras SavedModel)
tests/
```

Run keys in `ideal/paper.py` follow the paper:

| Keys | Paper |
|---|---|
| `homo_w{ω}`, `hetero_w{ω}` | Table "Performance Evaluation for Two Team Compositions", Fig. `train_MOR`, `hetero_beh` |
| `selection_iter1` … `selection_iter7` | Table "Parameters of Team Selection", Fig. `selection_stats` |
| `adjust_init`, `adjust_p1_iter{k}` (regular penalties), `adjust_p2_iter{k}` (modified penalties) | Table "Team Adjustment", Fig. `adjust_stats` |
| `ideal_w0`, `df_w0`, `df_w075`, `ideal_w075_scratch`, `df_w075_seed7` | Policies trained for the comparison with MATA baselines |

`FINAL_TEAMS` maps Team-1/2/3 to their runs. `BASELINE_POLICIES` maps each (team, controller) cell of the baseline grid to its run.

## Notes on the paper's runs

The code follows the paper's runs exactly. A few details of those runs differ from the manuscript text, and are recorded here so the results can be interpreted correctly:

- **Reward.** `R_D` is `max(-remaining demand, -8)`. The reconfiguration penalty applies only to moving between sites. Over-usage of 2 or more levels costs `10 ω_r` for the heterogeneous team and the adjustment runs, and `2 ω_r` for the homogeneous team. The team selection runs used `5 ω_r` (Iter1–5) or `10 ω_r` (Iter6–7), plus a small penalty for carrying an unused capability (`RewardConfig.idle_capability_penalty`).
- **Metrics.** Reconfigurations in the weight-sweep table are counted over the full 30-step episode. The homogeneous team's usage was computed with agent 2 listed as `[2, 2]`. `reproduce_tables.py` does the same so the published numbers are recovered.
- **Team selection.** After Iter2 the utility rule (`ζ_U = 0.7`) would keep agent `[0, 1]` (U = 0.735) and remove `[2, 0]` (U = 0.699). The run did the opposite. Iter7 was trained for 1,000 episodes, not 2,000.
- **Team adjustment.**
  - Iterations were trained for 3,000 episodes (Process-1 Iter1–2) or 6,000 episodes (the others).
  - In Process-1 Iter3 the lowest utility is 1.15, for agent `[1, 1]`, rather than the published 0.70. The next iteration removed agent `[0, 1]`.
  - Process-1 Iter4's capability gap used the rescue requirement "fire at level 2 or lower" instead of "fire at level 1".
  - Process-2 Iter1 was evaluated with `[2, 0]` as the sixth agent, which is also the team that Iter2 builds on. Later the same day, the run was repeated with `[2, 2]` as the sixth agent for 6,000 episodes, and that run overwrote the checkpoints. The released Process-2 Iter1 checkpoints are from the repeated run, so they do not regenerate the evaluated behavior data. It is the one run excluded from `evaluate_models.py`'s exact check. The tables use the saved behavior data of the evaluated run.
  - After Process-2 Iter2, the run removed agent `[2, 0]`, the lowest-utility agent (U = 0.93), which the table lists as `[0, 1]`.
- **Capability gap.** The gap is the mean over episodes of each episode's largest shortfall.
- **Warm starts.** Few-shot training loads each kept agent's Q-network. Its target network starts from a fresh initialization and is synchronized after two episodes.
- **Baseline policies at `ω_r = 0`.** The design-first and IDEAL-team policies at `ω_r = 0` were trained with the prohibitive −50 penalties still active (`RewardConfig(weight=0)`). The hand-picked teams' `ω_r = 0` policies had no penalties at all (`paper.UNSHAPED`).
- **Training time.** The baseline policies (6,000 episodes, 6 agents) took 2.1–3.1 hours each on the machine used for the comparison (`train_meta.json`). The original runs took 40–65 minutes.

## Citation

```bibtex
@article{wu2025ideal,
  title   = {Multi-Agent Team Co-Design of Behavior and Composition for Operational Requirements},
  author  = {Wu, Haochen and Kanchi, Anirudh and Bayrak, Alparslan Emrah and Sapunkov, Oleg B. and Epureanu, Bogdan I.},
  journal = {Autonomous Agents and Multi-Agent Systems},
  note    = {Under review},
  year    = {2025}
}
```

## License

Released under the [MIT License](LICENSE).
