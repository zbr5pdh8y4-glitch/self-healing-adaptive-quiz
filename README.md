# Self-Healing Adaptive Quiz

This repository contains the reference implementation for the paper:
**"Self-Healing Adaptive Quizzes via Belief-Space Modular Decision Architecture" (IJCAI 2026).**

The framework models the Adaptive Learning System (ALS) control problem as a continuous belief-space POMDP and implements a cost-aware hybrid planner (Algorithm 1) that activates intensive, long-horizon MCTS planning only when degradation is detected.

## Project layout

- `src/` — core implementation (BKT learner dynamics, POMDP env, planners, metrics)
- `experiments/` — scripts/notebooks to run simulations and plot/analyze results
- `data/` — data generation scripts (outputs are generated locally and are not tracked)
- `plots/` — generated plots (created locally)

## What is *not* committed

To keep the repo clean, generated artifacts are excluded via `.gitignore`, including:

- `data/synthetic_data.json` (generated synthetic learner logs)
- `data/results/*.json` (simulation outputs)
- `plots/*.png` (figures)

## Reproducing a basic run

1) Create the environment:
```bash
conda env create -f environment.yml
conda activate self-healing-als
```

2) Run the simulation (writes outputs to `data/results/raw_sim_output_parallel.json`):
```bash
python experiments/run_simulation.py
```

3) Plot trajectories (writes figures to `plots/`):
```bash
python experiments/plot_trajectories.py
```

4) Open the analysis notebook (reads `data/results/raw_sim_output_parallel.json`):
```bash
jupyter notebook experiments/analyze_results.ipynb
```

## Optional: generate synthetic logs for DKT training

```bash
python data/generate_synthetic_data.py
python -m src.models.train_dkt
```

## Notes

- The simulation settings are currently defined at the top of `experiments/run_simulation.py` for convenience.
- If you intend to reproduce the full paper-scale experiments (e.g., large `N_LEARNERS`, `N_PARTICLES`, `MCTS_N`), update those constants accordingly and expect higher runtime.

**License:** MIT
