import sys
import os

# --- Path Fix: Add project root to Python path ---
# Assumes the script is run from the project root or a subdirectory
# This ensures 'src' is resolvable
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
# ------------------------------------------------

import numpy as np
import json
from src.models.bkt_model import BKTModel # This import will now work!

# --- Configuration for Synthetic Data Generation ---
N_CONCEPTS = 10     
N_LEARNERS = 1000   
SEQ_LENGTH = 100    
INIT_MASTERY_PRIOR = 0.15 # Use a low prior for BKT models

# BKT Model Parameters (Must be consistent with the POMDP environment)
BKT_PARAMS = {
    'p_slip': 0.1, 
    'p_guess': 0.2, 
    'p_transit': 0.15 
}

def generate_learner_log(learner_id):
    """Generates a single learner's history of actions and results."""
    
    bkt = BKTModel(N_CONCEPTS, **BKT_PARAMS)
    
    # Initialize the true, hidden mastery state k_t as a binary vector (0 or 1)
    # P(k_t=1) = INIT_MASTERY_PRIOR
    k_true_binary = (np.random.rand(N_CONCEPTS) < INIT_MASTERY_PRIOR).astype(float)
    
    log = {
        'learner_id': learner_id,
        'actions': [],
        'results': [],
        'mastery_trace': [k_true_binary.tolist()], 
        'initial_mastery': k_true_binary.tolist()
    }
    
    for t in range(SEQ_LENGTH):
        # 1. Choose Action (Policy for data generation: Random action selection)
        a_t = np.random.randint(N_CONCEPTS)
        
        # 2. Generate Observation (o_t)
        o_t = bkt.observation(k_true_binary, a_t)
        
        # 3. Generate Next True State (k_{t+1})
        k_true_binary = bkt.transition(k_true_binary, a_t)
        
        # Log the interaction
        log['actions'].append(int(a_t))
        log['results'].append(int(o_t))
        log['mastery_trace'].append(k_true_binary.tolist())
        
    return log

def generate_synthetic_dataset():
    """Generates the full dataset of simulated learner logs."""
    
    dataset = {
        "description": f"Synthetic BKT Log for DKT Training/Validation ({N_LEARNERS} simulated learners)",
        "n_concepts": N_CONCEPTS,
        "sequence_length": SEQ_LENGTH,
        "bkt_params": BKT_PARAMS,
        "learner_logs": []
    }
    
    print(f"Generating {N_LEARNERS} learner logs (SEQ_LENGTH={SEQ_LENGTH})...")
    
    for i in range(N_LEARNERS):
        log = generate_learner_log(i)
        dataset['learner_logs'].append(log)
        
    print("Generation complete.")
    return dataset

if __name__ == '__main__':
    
    # Utility to handle NumPy arrays in JSON serialization
    class NumpyEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return json.JSONEncoder.default(self, obj)
            
    # Generate data
    synthetic_data = generate_synthetic_dataset()

    # Save data
    output_path = 'data/synthetic_data.json'
    with open(output_path, 'w') as f:
        json.dump(synthetic_data, f, indent=4, cls=NumpyEncoder)
        
    print(f"Synthetic data saved to {output_path}")