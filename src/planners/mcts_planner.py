import numpy as np
from src.models.pomdp_env import POMDPEnvironment
from copy import deepcopy
from .greedy_planner import GreedyPlanner 


class MCTSNode:
    def __init__(self, action=None, parent=None, is_terminal=False):
        self.action = action      # Action taken to reach this node
        self.parent = parent
        self.children = {}        # {observation: MCTSNode}
        self.visits = 0
        self.total_cost = 0.0     # Total accumulated distance (Cost)
        self.is_terminal = is_terminal
        self.particles = None     # Particle set at this node

class MCTSPlanner:
    """Implements MCTS for the recovery phase (horizon-based planning)"""
    def __init__(self, env: POMDPEnvironment, H=10, N=500, gamma=0.9, cost_lambda=0.0):
        self.env = env
        self.H = H            # Planning Horizon
        self.N = N            # Number of Simulations
        self.gamma = gamma
        self.cost_lambda = cost_lambda
        self.n_actions = env.n_actions

    def choose_action(self):        
        if self.env.particles is None or self.env.particles.size == 0:
            # Fallback for an uninitialized or empty particle set
            return np.random.randint(self.n_actions) 

        # 1. Initialize root node with current belief state
        root = MCTSNode()
        root.particles = self.env.particles

        for _ in range(self.N):
            # 2. Select: Traverse tree to find best leaf node (using UCB or similar)
            # (Simplified: Just run a simulation from the root)
            
            # 3. Expand: Choose action from root
            a_t = np.random.randint(self.n_actions) # Simplification: random action choice from root
            
            # 4. Rollout: Simulate for horizon H
            current_env = deepcopy(self.env)
            cost = self._rollout(current_env, a_t)
            
            # 5. Backpropagate (Simplified: only backpropagate to root)
            root.visits += 1
            root.total_cost += cost

        # Select the best action based on average cost
        # (Since we simplified selection/backprop, this isn't strictly MCTS, 
        # but represents horizon-based planning)
        
        # We need a proper action-based statistic. MCTS works by recording 
        # Q-values per action from the root.
        
        # --- Simplified Q-value tracking ---
        action_Q = {a: {'visits': 0, 'cost_sum': 0.0} for a in range(self.n_actions)}
        
        for _ in range(self.N):
            a_t = np.random.randint(self.n_actions)
            current_env = deepcopy(self.env)
            cost = self._rollout(current_env, a_t)
            
            action_Q[a_t]['visits'] += 1
            action_Q[a_t]['cost_sum'] += cost
        
        best_action = -1
        min_avg_cost = np.inf

        for a_t, data in action_Q.items():
            if data['visits'] > 0:
                avg_cost = data['cost_sum'] / data['visits']
                if avg_cost < min_avg_cost:
                    min_avg_cost = avg_cost
                    best_action = a_t
        
        return best_action

    def _rollout(self, env: POMDPEnvironment, initial_a_t):
        """Simulates sequence of actions for horizon H using a rollout policy (Greedy)"""
        total_discounted_cost = 0
        current_env = env
        
        # The first action is chosen by the outer loop
        a_t = initial_a_t 
        
        # Use a simple greedy rollout policy (as mentioned in the paper's MCTS details)
        greedy_planner = GreedyPlanner(current_env) 
        
        for h in range(self.H):
            # Cost at this step
            D_b = current_env.get_distance_metric()
            # Full cost includes fatigue (simplified: constant cost for all rollout actions)
            cost_at_h = D_b + self.cost_lambda * 0.1 
            total_discounted_cost += (self.gamma ** h) * cost_at_h

            # Execute action a_t in simulation (need a simulated observation!)
            # Simulate a single observation (o=1 or o=0) based on current belief's average mastery
            mean_mastery_target = np.mean(current_env.particles[:, a_t])
            p_o1 = mean_mastery_target * (1 - current_env.bkt.p_slip) + \
                   (1 - mean_mastery_target) * current_env.bkt.p_guess
            o_t = 1 if np.random.rand() < p_o1 else 0
            
            # Update the belief in the simulation environment
            current_env.update_belief(a_t, o_t)
            
            # Choose next action using the rollout policy
            a_t = greedy_planner.choose_action()
            
        return total_discounted_cost
