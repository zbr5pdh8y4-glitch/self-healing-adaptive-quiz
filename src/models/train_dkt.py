import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import json
import os

# --- Path Fix to ensure DKTModel is found ---
# Use relative import for the DKTModel class
from .dkt_baseline import DKTModel 

# --- Configuration ---
DATA_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../data/synthetic_data.json'))
WEIGHTS_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../data/dkt_weights.pth'))

HIDDEN_SIZE = 200
N_EPOCHS = 10
BATCH_SIZE = 32
LEARNING_RATE = 0.001

# --- Device Setup ---
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

# --- Dataset and DataLoader ---

class DKTDataset(Dataset):
    """Dataset for Deep Knowledge Tracing: processes raw logs into sequences."""
    def __init__(self, data_path):
        with open(data_path, 'r') as f:
            data = json.load(f)
        
        self.n_concepts = data['n_concepts']
        self.learner_logs = data['learner_logs']

    def __len__(self):
        return len(self.learner_logs)

    def __getitem__(self, idx):
        log = self.learner_logs[idx]
        seq_len = len(log['actions'])
        
        # 1. Create Input Sequence (Action + Result)
        input_seq = np.zeros((seq_len, 2 * self.n_concepts), dtype=np.float32)
        
        # 2. Create Target Sequence (Prediction Target is the NEXT RESULT for the NEXT ACTION)
        # Note: The target for DKT at time t is the result of the action taken at time t+1
        target_seq = np.zeros(seq_len, dtype=np.float32)
        target_indices = np.zeros(seq_len, dtype=np.int64)

        for t in range(seq_len):
            action = log['actions'][t]
            result = log['results'][t]
            
            # Input: One-hot for action (0: N_C-1) and one-hot for action * result (N_C: 2*N_C - 1)
            input_seq[t, action] = 1.0 # Action taken at time t
            input_seq[t, self.n_concepts + action] = result # Result of action at time t
            
            # Target is the result and concept index of the action taken at the *next* step
            if t < seq_len - 1:
                target_seq[t] = log['results'][t+1]
                target_indices[t] = log['actions'][t+1]
            else:
                target_seq[t] = -1 # Sentinel value for loss masking
                target_indices[t] = -1 # Sentinel value
                
        # DKT loss is typically masked, so we also return a mask tensor
        mask = (target_seq != -1)

        return torch.from_numpy(input_seq), torch.from_numpy(target_seq).float(), torch.from_numpy(target_indices), torch.from_numpy(mask)

# --- Training Logic ---

def train_dkt():
    # 1. Load Data
    try:
        dataset = DKTDataset(DATA_PATH)
    except FileNotFoundError:
        print(f"Error: Data file not found at {DATA_PATH}. Please run generate_synthetic_data.py first.")
        return
        
    data_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # 2. Initialize Model and Optimizer
    model = DKTModel(n_concepts=dataset.n_concepts, hidden_size=HIDDEN_SIZE).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.BCELoss(reduction='none') # Use none to allow for masking

    # 3. Training Loop
    print(f"Starting DKT Training for {N_EPOCHS} epochs on device: {DEVICE}...")
    
    for epoch in range(N_EPOCHS):
        model.train()
        total_loss = 0
        
        for input_seq, target_seq, target_indices, mask in data_loader:
            optimizer.zero_grad()
            
            # Move data to the device
            input_seq = input_seq.to(DEVICE)
            target_seq = target_seq.to(DEVICE)
            target_indices = target_indices.to(DEVICE)
            mask = mask.to(DEVICE)
            
            # Forward pass: output_mastery shape is [Batch, Seq_Len, N_Concepts]
            output_mastery, _ = model(input_seq)
            
            # --- DKT Loss Calculation ---
            
            # 1. Gather: Select the prediction for the concept that was actually attempted next.
            # predictions shape: [Batch, Seq_Len, 1]
            predicted_success_prob = output_mastery.gather(dim=2, index=target_indices.unsqueeze(-1)).squeeze(-1) # [Batch, Seq_Len]
            
            # 2. Calculate Loss: BCELoss per element
            element_loss = criterion(predicted_success_prob, target_seq)
            
            # 3. Apply Mask: Only calculate loss where the action was valid (mask=True)
            masked_loss = element_loss * mask.float()
            
            # Final loss is the mean of the unmasked losses
            loss = masked_loss.sum() / mask.sum()
            
            # Backward pass and optimization
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{N_EPOCHS}, Loss: {total_loss / len(data_loader):.4f}")

    # 4. Save Weights
    os.makedirs(os.path.dirname(WEIGHTS_PATH), exist_ok=True)
    torch.save(model.state_dict(), WEIGHTS_PATH)
    print(f"DKT model saved to {WEIGHTS_PATH}")

if __name__ == '__main__':
    # Fix the import path issue when running from a sub-directory
    import sys
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
    
    train_dkt()