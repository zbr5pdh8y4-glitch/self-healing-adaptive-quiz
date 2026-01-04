import numpy as np
from src.models.bkt_model import BKTModel

class POMDPEnvironment:
    """
    Manages the Observable Belief State (b_t) and the Distance Metric D(b_t).
    Uses Particle Filtering for continuous belief tracking (b_t is a set of particles).
    """
    def __init__(self, n_concepts, n_particles=1000, model_params=None):
        self.n_concepts = n_concepts
        self.n_particles = n_particles
        self.bkt = BKTModel(n_concepts, **(model_params or {}))
        self.particles = self._initialize_particles()
        self.k_star = self.bkt.k_star
        self.n_actions = n_concepts # One action per concept

    def _initialize_particles(self):
        """Initializes particles to a uniform/uninformative prior (e.g., k_i ~ 0.5)"""
        # Particles are a matrix of (n_particles x n_concepts)
        return np.random.rand(self.n_particles, self.n_concepts)

    def update_belief(self, a_t, o_t):
        """
        Performs the BKT transition (dynamics) and Bayesian update (observation) 
        using Particle Filtering/Sequential Monte Carlo (SMC).
        """
        new_particles = []
        weights = []

        # 1. Prediction (Transition all particles)
        for k_p in self.particles:
            k_p_pred = self.bkt.transition(k_p, a_t)
            
            # 2. Update (Weight by likelihood of observation o_t)
            weight = self._likelihood(k_p_pred, a_t, o_t)
            
            new_particles.append(k_p_pred)
            weights.append(weight)

        weights = np.array(weights)
        weights /= weights.sum()

        # 3. Resampling (Multinomial resampling based on weights)
        indices = np.random.choice(self.n_particles, size=self.n_particles, p=weights)
        self.particles = np.array(new_particles)[indices]

    def _likelihood(self, k_p, a_t, o_t):
        """P(o_t | k_p, a_t) from BKT model"""
        target_i = a_t
        
        # Calculate P(Correct) based on the particle's mastery k_p[target_i]
        # This is the core belief update logic: probability of observing o_t given the particle state k_p
        
        if o_t == 1: # Observed Correct
            # P(Correct | k) = k * (1 - p_slip) + (1 - k) * p_guess
            # Since k_p is simplified to 0 or 1 mastery in BKT, use the exact BKT observation likelihood
            if k_p[target_i] == 1.0:
                return 1.0 - self.bkt.p_slip
            else:
                return self.bkt.p_guess
        else: # Observed Incorrect
            if k_p[target_i] == 1.0:
                return self.bkt.p_slip
            else:
                return 1.0 - self.bkt.p_guess
                
    def get_distance_metric(self):
        """Calculates D(b_t) = E[||k - k*||_1] over the particle set b_t"""
        # D(b_t) = Sum_{i=1}^n E[|k_i - 1|]
        # Since k* = 1, this is Sum_{i=1}^n E[|k_i - 1|] = Sum_{i=1}^n E[1 - k_i]
        
        # E[k_i] is the mean mastery level across all particles for concept i
        mean_mastery = np.mean(self.particles, axis=0)
        
        # L1 distance to mastery (k*=1)
        D_b = np.sum(np.abs(mean_mastery - self.k_star))
        
        return D_b
        
    def get_effective_cost(self, a_t, cost_lambda):
        """Calculates the full cost for the objective function"""
        D_b = self.get_distance_metric()
        
        # Fatigue cost: Assumed to be higher for "recovery" actions (e.g., complex tutorials)
        # For simplicity, assume all actions have a constant cost, and recovery actions have a multiplier
        # Since in this simple setup, all actions a_t are equal, we define a cost proxy
        
        # Placeholder for Cost_fatigue(a_t): assume standard actions have cost 0.1, high-cost have cost 1.0
        # In the *actual* hybrid planner, we'd only apply lambda to the recovery action sequence.
        
        # For this D(b_t) call, we only return the primary metric. The planner handles the full J(pi) objective.
        return D_b