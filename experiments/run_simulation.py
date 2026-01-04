import sys
import os
import time
import json
import numpy as np
from multiprocessing import Pool, cpu_count
from functools import partial

# --- CRITICAL FIX: Ensure project root is on the path for imports ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..'))
if project_root not in sys.path:
    sys.path.append(project_root)
# --------------------------------------------------------------------

# Import core modules
from src.models.pomdp_env import POMDPEnvironment
from src.planners.hybrid_planner import HybridPlanner
from src.planners.mcts_planner import MCTSPlanner
from src.planners.greedy_planner import GreedyPlanner
from src.models.dkt_baseline import DKTPlanner # Assuming DKTPlanner is imported


# --- Configuration (Ensure these match the environment) ---
N_CONCEPTS = 10     
N_LEARNERS = 10      # Use 10 for quick testing/debugging
TAU = 0.6
TIME_HORIZON = 200  
MCTS_H = 10
MCTS_N = 2          # Low N for faster testing
COST_LAMBDA = 0.5   
SHOCK_TIME = 50     
N_PARTICLES = 2    # Low N_PARTICLES for faster testing
DKT_WEIGHTS_PATH = os.path.abspath(os.path.join(project_root, 'data/dkt_weights.pth'))


# Utility to handle NumPy arrays in JSON serialization
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return json.JSONEncoder.default(self, obj)

# --- INNER CLASS DEFINITIONS (Picklable wrappers) ---
class ContinuousMCTSPlanner(MCTSPlanner):
    """Wrapper to make MCTSPlanner act like the Continuous Baseline."""
    def __init__(self, env, tau=None, H=10, N=500, gamma=0.9, cost_lambda=0.0):
        super().__init__(env, H=H, N=N, gamma=gamma, cost_lambda=cost_lambda)

class DKTPlannerWrapper(DKTPlanner):
    """Wrapper to handle the shared run_single_simulation argument signature."""
    def __init__(self, env: POMDPEnvironment, tau=None, H=None, N=None, gamma=None, cost_lambda=None):
        # Base DKTPlanner must be robust to *args, **kwargs
        super().__init__(env.n_concepts, path_to_weights=DKT_WEIGHTS_PATH) 

# --- SCENARIO LOGIC ---
def apply_disturbance(env: POMDPEnvironment, k_true, t: int, scenario: str):
    """Applies the disturbance logic based on the scenario and current time t."""
    
    # 50% drop in 4 concepts at t=50
    if scenario == 'shock' and t == SHOCK_TIME:
        shock_indices = np.random.choice(env.n_concepts, 4, replace=False)
        env.particles[:, shock_indices] *= 0.5 
        k_true[shock_indices] *= 0.5 
        return k_true
        
    # 5% reduction every 10 steps after SHOCK_TIME
    if scenario == 'frequent' and t >= SHOCK_TIME and (t - SHOCK_TIME) % 10 == 0:
        frequent_indices = np.random.choice(env.n_concepts, 4, replace=False)
        env.particles[:, frequent_indices] *= 0.95 
        k_true[frequent_indices] *= 0.95
        return k_true
    
    # Gradual/Persistent Degradation (1% reduction every 10 steps for 50 steps)
    if scenario == 'gradual' and t >= SHOCK_TIME and t <= SHOCK_TIME + 50 and (t - SHOCK_TIME) % 10 == 0:
        gradual_indices = np.random.choice(env.n_concepts, 4, replace=False)
        env.particles[:, gradual_indices] *= 0.99
        k_true[gradual_indices] *= 0.99
        return k_true
        
    return k_true

# --- MAIN WORKER FUNCTION ---
def run_single_simulation(PlannerClass, cost_lambda, sim_id, policy_name, scenario_name):
    """Function run by a single process for one learner simulation."""
    
    # 1. Environment and Planner Setup
    env = POMDPEnvironment(n_concepts=N_CONCEPTS, n_particles=N_PARTICLES)
    
    # --- CRITICAL FIX: Decouple Initialization based on Planner Type ---
    # The planner call must use only the arguments it needs.
    if PlannerClass in (HybridPlanner, ContinuousMCTSPlanner):
        # MCTS/Hybrid planners need all the parameters
        planner = PlannerClass(env, tau=TAU, H=MCTS_H, N=MCTS_N, gamma=0.9, cost_lambda=cost_lambda)
    elif PlannerClass in (GreedyPlanner, DKTPlannerWrapper):
        # DKT/Greedy planners only need the environment (and handle any extras gracefully)
        planner = PlannerClass(env=env) 
    else:
        raise ValueError(f"Unknown planner class passed: {PlannerClass.__name__}")
    # --------------------------------------------------------------------

    D_history = []
    is_degraded_history = []
    
    # True state tracking 
    k_true = (np.random.rand(N_CONCEPTS) < 0.15).astype(float) # Low initial mastery
    
    start_time = time.time()
    
    for t in range(TIME_HORIZON):
        D_t = env.get_distance_metric()
        D_history.append(D_t)
        
        # 1. Apply Disturbance Logic
        k_true = apply_disturbance(env, k_true, t, scenario_name)
            
        is_degraded = D_t > TAU
        is_degraded_history.append(is_degraded)
        
        # 2. Planner Chooses Action
        action = planner.choose_action()
        
        # 3. Environment Executes Action (True state transition)
        k_true = env.bkt.transition(k_true, action)
        
        # 4. Observation
        observation = env.bkt.observation(k_true, action)
        
        # 5. Belief Update
        env.update_belief(action, observation)
        
        # DKT Planner also needs to track the history independently
        if isinstance(planner, DKTPlannerWrapper):
            planner.update_history(action, observation)
        
        # --- Progress Print for single run (Prints to console) ---
        if (t + 1) % 50 == 0:
            current_time = time.time()
            print(f"[{policy_name}-{scenario_name}] Sim {sim_id}/{N_LEARNERS}: Step {t+1}/{TIME_HORIZON}. D={D_t:.3f}. Time: {current_time - start_time:.1f}s")
        
    time_taken = time.time() - start_time
    
    # Return value must be a tuple: D_history (list), Degraded_history (list of int), Time_taken (float)
    is_degraded_int = [1 if x else 0 for x in is_degraded_history]
    return D_history, is_degraded_int, time_taken 


# --- Function to save the current results dictionary ---
def save_current_results(results_dict):
    output_path = 'data/results/raw_sim_output_parallel.json'
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(results_dict, f, cls=NumpyEncoder, indent=4)


# --- MAIN FUNCTION ---
def run_all_simulations():
    
    policies = {
        'sh_lambda0': HybridPlanner, 
        'sh_lambda0_5': HybridPlanner, 
        'sh_lambda0_1': HybridPlanner, # <-- ADDED MISSING POLICY
        'greedy': GreedyPlanner,
        'cont_mcts': ContinuousMCTSPlanner,
        'dkt': DKTPlannerWrapper 
    }
    
    SCENARIOS = ['shock', 'gradual', 'frequent'] # All three scenarios
    
    # Load any existing results to continue from (Robustness)
    try:
        with open('data/results/raw_sim_output_parallel.json', 'r') as f:
            final_results = json.load(f)
        print("Loaded existing partial results. Resuming simulation.")
    except (FileNotFoundError, json.JSONDecodeError):
        final_results = {}
    
    # Set number of processes 
    num_processes = cpu_count() // 2
    if num_processes < 1: num_processes = 1
    print(f"Starting parallel simulation on {num_processes} cores...")
    
    
    # --- SCENARIO LOOP ---
    for scenario_name in SCENARIOS:
        
        print(f"\n================ Running SCENARIO: {scenario_name.upper()} ================")
        
        for policy_name_base, PlannerClass in policies.items():
            
            # Create a unique key for the results file (e.g., 'shock_sh_lambda0')
            policy_name_full = f"{scenario_name}_{policy_name_base}"

            if policy_name_full in final_results:
                print(f"Skipping policy '{policy_name_full}': Already found in results file.")
                continue
                
            print(f"\n--- Running {N_LEARNERS} parallel simulations for {policy_name_full}... ---")
            
            # Determine lambda (CRITICAL FIX: Correctly determine lambda for ALL sh_lambda policies)
            if 'lambda0_5' in policy_name_full:
                current_lambda = 0.5
            elif 'lambda0_1' in policy_name_full:
                current_lambda = 0.1 # <-- ADDED LAMBDA 0.1 VALUE
            else:
                current_lambda = 0.0
            
            # Create argument list for the pool. Tuple of (PlannerClass, cost_lambda, sim_id, policy_name_full, scenario_name)
            sim_args = []
            for i in range(N_LEARNERS):
                sim_args.append((PlannerClass, current_lambda, i, policy_name_full, scenario_name))
            
            # --- PARALLEL EXECUTION ---
            try:
                with Pool(num_processes) as p:
                    # Use p.starmap with the list of tuples
                    all_results = p.starmap(run_single_simulation, sim_args) 
                    
            except KeyboardInterrupt:
                print("\nCaught KeyboardInterrupt. Terminating pool and saving current progress.")
                p.terminate()
                p.join()
                break 
                
            # Process and store the completed policy results
            if all_results: 
                final_results[policy_name_full] = {
                    'D_hist': [res[0] for res in all_results],
                    'Degraded_hist': [res[1] for res in all_results],
                    'Time_taken': [res[2] for res in all_results],
                    'N_sims': N_LEARNERS
                }
                # Save results immediately after policy completion
                save_current_results(final_results)
                print(f"Policy '{policy_name_full}' completed and saved successfully.")
        
    # Final saving (in case of total completion)
    save_current_results(final_results)
    print("\nAll simulations completed or interrupted. Final results saved.")


if __name__ == '__main__':
    run_all_simulations()