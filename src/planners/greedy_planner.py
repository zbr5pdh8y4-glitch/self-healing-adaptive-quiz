import numpy as np
from src.models.pomdp_env import POMDPEnvironment
from copy import deepcopy

class GreedyPlanner:
    """Implements Algorithm 2: The Myopic/Nominal Policy (non-self-healing baseline)"""
    def __init__(self, env: POMDPEnvironment, **kwargs): 
        self.env = env
        self.n_actions = env.n_actions

    def choose_action(self):
        if self.env.particles is None or self.env.particles.size == 0:
            # Fallback for an uninitialized or empty particle set
            return np.random.randint(self.n_actions) 
        
        best_action = -1
        min_expected_D = np.inf

        # Iterate over all possible actions
        for a_t in range(self.n_actions):
            expected_D = 0
            
            # Estimate expected next distance by averaging over possible observations (0 and 1)
            # This requires simulating the belief update for each possible observation.
            
            # --- Simplification: Since belief update is stochastic (resampling), 
            # we average across a small set of future simulations ---
            
            n_sims = 10 # Number of simulations for expectation

            for _ in range(n_sims):
                # 1. Simulate transition for true state (BKT model is needed for observation!)
                # Note: POMDP planners work by simulating the world and its observation process.
                # In this simplified setup, we must simulate the environment's observation process.
                
                # To calculate E[D(b_{t+1})], we need to integrate over P(o | b_t, a_t)
                # This requires calculating the probability of observing o=0 and o=1
                
                # --- The correct way (SMC/Particle Filter approach): ---
                # 1. Copy current particle set
                temp_env = deepcopy(self.env)
                
                # 2. Get the probability of observing o=0 and o=1 given the current particles
                p_obs_0, p_obs_1 = self._get_observation_probabilities(temp_env.particles, a_t)
                
                # 3. For each observation, calculate the resulting D(b_{t+1})
                
                # Sim 1: Observation o=0
                env_0 = deepcopy(self.env)
                env_0.update_belief(a_t, 0)
                D_0 = env_0.get_distance_metric()
                
                # Sim 2: Observation o=1
                env_1 = deepcopy(self.env)
                env_1.update_belief(a_t, 1)
                D_1 = env_1.get_distance_metric()
                
                expected_D_sim = p_obs_0 * D_0 + p_obs_1 * D_1
                expected_D += expected_D_sim
            
            avg_expected_D = expected_D / n_sims

            if avg_expected_D < min_expected_D:
                min_expected_D = avg_expected_D
                best_action = a_t
                
        return best_action

    def _get_observation_probabilities(self, particles, a_t):
        """Estimate P(o=0) and P(o=1) by averaging likelihoods over current particles."""
        p_o1_sum = 0
        p_o0_sum = 0
        
        for k_p in particles:
            # P(o=1 | k_p, a_t)
            if k_p[a_t] == 1.0:
                p_o1_sum += 1.0 - self.env.bkt.p_slip
            else:
                p_o1_sum += self.env.bkt.p_guess
                
        p_o1 = p_o1_sum / len(particles)
        p_o0 = 1.0 - p_o1 # P(o=0) = 1 - P(o=1)
        
        return p_o0, p_o1