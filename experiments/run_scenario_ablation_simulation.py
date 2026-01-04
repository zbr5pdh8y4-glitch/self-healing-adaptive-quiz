import sys
import os
import time
import json
import numpy as np
from multiprocessing import Pool, cpu_count

# --- put project root on path ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.models.pomdp_env import POMDPEnvironment
from src.planners.hybrid_planner import HybridPlanner

# ---------------- CONFIG ----------------
N_CONCEPTS = 10
TAU = 0.6
TIME_HORIZON = 200
SHOCK_TIME = 50
N_PARTICLES = 2

# Keep this small to run quickly (this file is optional — you can skip it and only use reverse-engineering)
N_LEARNERS = 20

MCTS_H = 10
MCTS_N = 2
GAMMA = 0.9
COST_LAMBDA = 0.0

OUT_FILE = 'data/results/scenario_ablation_raw.json'
# ---------------------------------------


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return json.JSONEncoder.default(self, obj)


def apply_disturbance(env: POMDPEnvironment, k_true, t: int, scenario: str):
    # Single shock at t=50 (50% drop in 4 concepts)
    if scenario == 'shock' and t == SHOCK_TIME:
        idx = np.random.choice(env.n_concepts, 4, replace=False)
        env.particles[:, idx] *= 0.5
        k_true[idx] *= 0.5
        return k_true

    # Frequent disturbances: 5% reduction every 10 steps after t=50
    if scenario == 'frequent' and t >= SHOCK_TIME and (t - SHOCK_TIME) % 10 == 0:
        idx = np.random.choice(env.n_concepts, 4, replace=False)
        env.particles[:, idx] *= 0.95
        k_true[idx] *= 0.95
        return k_true

    # Gradual degradation: 1% reduction every 10 steps for 50 steps after t=50
    if scenario == 'gradual' and t >= SHOCK_TIME and t <= SHOCK_TIME + 50 and (t - SHOCK_TIME) % 10 == 0:
        idx = np.random.choice(env.n_concepts, 4, replace=False)
        env.particles[:, idx] *= 0.99
        k_true[idx] *= 0.99
        return k_true

    return k_true


def run_one(sim_id: int, scenario: str):
    env = POMDPEnvironment(n_concepts=N_CONCEPTS, n_particles=N_PARTICLES)
    planner = HybridPlanner(env, tau=TAU, H=MCTS_H, N=MCTS_N, gamma=GAMMA, cost_lambda=COST_LAMBDA)

    D_hist = []
    k_true = (np.random.rand(N_CONCEPTS) < 0.15).astype(float)

    t0 = time.time()
    for t in range(TIME_HORIZON):
        D_hist.append(float(env.get_distance_metric()))
        k_true = apply_disturbance(env, k_true, t, scenario)

        action = planner.choose_action()
        k_true = env.bkt.transition(k_true, action)
        obs = env.bkt.observation(k_true, action)
        env.update_belief(action, obs)

    return D_hist, float(time.time() - t0)


def main():
    os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
    scenarios = ['shock', 'gradual', 'frequent']

    num_proc = max(1, cpu_count() // 2)
    results = {}

    for sc in scenarios:
        print(f"Running scenario: {sc} with N={N_LEARNERS} learners on {num_proc} processes")
        with Pool(num_proc) as p:
            out = p.starmap(run_one, [(i, sc) for i in range(N_LEARNERS)])

        D = [x[0] for x in out]
        times = [x[1] for x in out]
        results[sc] = {"D_hist": D, "Time_taken": times, "N_sims": len(D)}

    with open(OUT_FILE, 'w') as f:
        json.dump(results, f, indent=2, cls=NumpyEncoder)

    print(f"Saved: {OUT_FILE}")


if __name__ == "__main__":
    main()
