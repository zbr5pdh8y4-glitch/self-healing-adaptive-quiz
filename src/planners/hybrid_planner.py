import numpy as np
from src.models.pomdp_env import POMDPEnvironment
from .greedy_planner import GreedyPlanner
from .mcts_planner import MCTSPlanner

class HybridPlanner:
    """
    Implements Algorithm 1: Self-Healing Belief-Space Adaptive Quiz.
    Switches between Nominal (Greedy) and Recovery (MCTS) policies.
    """
    def __init__(self, env: POMDPEnvironment, tau=0.6, H=10, N=500, gamma=0.9, cost_lambda=0.0):
        self.env = env
        self.tau = tau             # Degradation Threshold (tau)
        self.cost_lambda = cost_lambda
        
        # Initialize planners with the environment and parameters
        self.nominal_planner = GreedyPlanner(env)
        # Pass all relevant MCTS parameters
        self.recovery_planner = MCTSPlanner(env, H=H, N=N, gamma=gamma, cost_lambda=cost_lambda)

    def choose_action(self):
        # 1. Calculate Distance Metric D_t
        D_t = self.env.get_distance_metric()

        # 2. Check Degradation Condition (IF D_t > tau)
        if D_t > self.tau:
            # STATE: PLANNING (Recovery Mode)
            # print(f"Degradation Detected (D={D_t:.3f}). Initiating MCTS Recovery...") # Removed for faster logging
            action = self.recovery_planner.choose_action()
        else:
            # STATE: NOMINAL (Greedy Mode)
            action = self.nominal_planner.choose_action()
            
        return action