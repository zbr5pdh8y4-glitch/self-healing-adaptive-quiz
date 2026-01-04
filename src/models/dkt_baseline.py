import torch
import torch.nn as nn
import numpy as np

# --- Device Setup ---
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

class DKTModel(nn.Module):
    """
    Core RNN-based DKT model structure. 
    """
    def __init__(self, n_concepts, hidden_size=200):
        super(DKTModel, self).__init__()
        self.n_concepts = n_concepts
        # Fix: n_concepts must be an integer here.
        self.input_size = 2 * n_concepts 
        self.hidden_size = hidden_size
        
        # Simple LSTM/GRU architecture
        self.rnn = nn.LSTM(self.input_size, hidden_size, batch_first=True)
        self.output_layer = nn.Linear(hidden_size, n_concepts) # Output P(Mastery) for all concepts

    def forward(self, x, hidden=None):
        # x is the sequence of (Action, Result) one-hot vectors
        output, hidden = self.rnn(x, hidden)
        
        output = self.output_layer(output)
        # Apply sigmoid to get probability of mastery (0 to 1)
        return torch.sigmoid(output), hidden

class DKTPlanner:
    """Implements the DKT-based Myopic Planner (Non-Self-Healing SOTA Baseline)"""
    # CRITICAL FIX: Only accept needed args first, and use *args, **kwargs to catch the rest.
    def __init__(self, n_concepts, path_to_weights='data/dkt_weights.pth', *args, **kwargs):
        
        # Check to ensure n_concepts is actually an integer, not the full environment object.
        # If it's an object, we must extract the integer.
        if isinstance(n_concepts, object) and hasattr(n_concepts, 'n_concepts'):
            n_concepts = n_concepts.n_concepts 
            
        self.n_concepts = n_concepts
        # DKTModel is now guaranteed to receive an integer:
        self.model = DKTModel(n_concepts).to(DEVICE)
        self.device = DEVICE
            
        # In a real scenario, weights would be loaded here:
        # self.model.load_state_dict(torch.load(path_to_weights, map_location=self.device))
        self.model.eval()
        self.history = [] # Tracks the sequence of (Action, Observation)

    def _history_to_input(self, history):
        # Convert list of (action, observation) to DKT's one-hot input sequence
        # This function must be robust enough to handle history of length 0 or 1
        
        if not history:
            return torch.zeros(1, 1, 2 * self.n_concepts, device=self.device) # Empty history
            
        seq_len = len(history)
        input_seq = np.zeros((1, seq_len, 2 * self.n_concepts), dtype=np.float32)
        
        for t, (action, result) in enumerate(history):
            input_seq[0, t, action] = 1.0
            input_seq[0, t, self.n_concepts + action] = result

        return torch.from_numpy(input_seq).to(self.device)


    def _get_current_mastery_prediction(self):
        """Returns the DKT's prediction of P(Mastery) for all concepts (P(k_i=1 | History))"""
        
        # DKT predicts the next step's mastery, so we use the entire history as input
        input_seq = self._history_to_input(self.history)
        
        with torch.no_grad():
            output, _ = self.model(input_seq)
            # Output is [Batch=1, Seq_Len, N_Concepts]. We need the last time step.
            return output.squeeze(0)[-1].cpu().numpy()

    def choose_action(self):
        """
        Myopic DKT action: Choose the action a_t that targets the concept 
        with the lowest predicted mastery (P(k_i=1)).
        """
        current_P_mastery = self._get_current_mastery_prediction()
        
        # DKT Policy: argmin_i P(Mastery) -> argmax_i (1 - P(Mastery))
        # Choose the concept with the highest predicted deficiency.
        
        mastery_deficiency = 1.0 - current_P_mastery
        
        # Get the index (concept ID) of the max deficiency
        best_action = np.argmax(mastery_deficiency)

        return int(best_action)

    def update_history(self, a_t, o_t):
        self.history.append((a_t, o_t))