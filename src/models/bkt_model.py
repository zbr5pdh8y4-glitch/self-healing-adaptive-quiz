import numpy as np

class BKTModel:
    """
    Dynamic Bayesian Knowledge Tracing Model (The Learner/Environment Model)
    Models the true (unobservable) state and the noisy observation process.
    The true mastery state (k_t) is a binary vector (0 or 1).
    """
    def __init__(self, n_concepts, p_slip=0.1, p_guess=0.2, p_transit=0.15):
        self.n_concepts = n_concepts
        # BKT parameters
        self.p_slip = p_slip      # P(Incorrect | Mastered)
        self.p_guess = p_guess    # P(Correct | Not Mastered)
        self.p_transit = p_transit# P(Mastered_t+1 | Not Mastered_t)
        self.k_star = np.ones(n_concepts) # Target state (full mastery)

    def transition(self, k_t, a_t):
        """
        Calculates k_{t+1} from k_t and action a_t (unobservable state update).
        k_t must be a binary vector [0, 1].
        a_t is the index of the concept being targeted.
        """
        k_t1 = k_t.copy()
        target_i = a_t
        
        # Mastery acquisition only happens if not already mastered (k_t[i] == 0)
        if k_t[target_i] == 0:
            # P(k_{t+1}=1 | k_t=0, a_t) = P_transit
            if np.random.rand() < self.p_transit:
                k_t1[target_i] = 1.0 # Acquired mastery
        
        # Mastery persistence (simplified: P(k_{t+1}=1 | k_t=1) = 1)
        # In more complex BKT models, there is a P_forgetting, but it's not used here.

        return k_t1

    def observation(self, k_t, a_t):
        """
        Calculates observation o_t from k_t (noisy response).
        o_t = 1 (Correct) or 0 (Incorrect).
        """
        target_i = a_t
        
        if k_t[target_i] == 1.0:
            # Mastered: P(Correct) = 1 - P(Slip)
            p_correct = 1.0 - self.p_slip
        else:
            # Not Mastered: P(Correct) = P(Guess)
            p_correct = self.p_guess

        return 1 if np.random.rand() < p_correct else 0