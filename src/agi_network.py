import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

class AGIFeatureExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, seq_len=30, input_dim=4, d_model=128):
        # We add +2 for the portfolio context (position and relative net worth)
        super().__init__(observation_space, features_dim=d_model + 2)
        
        self.seq_len = seq_len
        self.input_dim = input_dim

        # 1. TCN (Temporal Convolutional Network) - Extracts local "shapes"
        self.cnn = nn.Sequential(
            nn.Conv1d(input_dim, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, d_model, kernel_size=3, padding=1),
            nn.BatchNorm1d(d_model),
            nn.ReLU()
        )

        # 2. Bi-GRU - Captures dual-direction momentum
        self.gru = nn.GRU(d_model, d_model // 2, bidirectional=True, batch_first=True)

        # 3. Multi-Head Attention - Focuses on high-impact days
        self.attention = nn.MultiheadAttention(embed_dim=d_model, num_heads=4, batch_first=True)
        
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, obs):
        batch_size = obs.shape[0]
        
        # Split: Sequence (market data) and Context (portfolio state)
        seq_size = self.seq_len * self.input_dim
        seq = obs[:, :seq_size].view(batch_size, self.seq_len, self.input_dim)
        ctx = obs[:, seq_size:] # shape: (batch, 2)

        # CNN: (batch, channels, length)
        x = seq.transpose(1, 2)
        x = self.cnn(x)
        
        # GRU: (batch, length, channels)
        x = x.transpose(1, 2)
        x, _ = self.gru(x)
        
        # Attention
        attn_out, _ = self.attention(x, x, x)
        x = self.layer_norm(x + attn_out) # Residual connection
        
        # Global Pooling: Use the final state as the "summary" of the window
        last_state = x[:, -1, :]
        
        # Concatenate market summary with portfolio context
        return torch.cat([last_state, ctx], dim=1)