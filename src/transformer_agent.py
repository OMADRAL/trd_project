# transformer_agent.py — OPTION B
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

class UniversalMarketTransformer(BaseFeaturesExtractor):
    """
    Processes raw OHLCV sequences via attention.
    Discovers RSI/MACD-like patterns by itself.
    Same weights work for ANY stock/crypto/forex.
    """
    def __init__(self, observation_space,
                 seq_len=29, input_dim=4,
                 d_model=64, nhead=4, num_layers=2):
        super().__init__(observation_space, features_dim=d_model)

        self.seq_len   = seq_len
        self.input_dim = input_dim

        # Project raw features into model dimension
        self.input_proj = nn.Linear(input_dim, d_model)

        # Positional encoding — gives sense of time
        self.pos_enc = nn.Parameter(
            torch.randn(seq_len, d_model) * 0.01
        )

        # Transformer — learns market patterns autonomously
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=128,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

    def forward(self, obs):
        batch = obs.shape[0]
        # Remove last 2 context values, reshape into sequence
        seq = obs[:, :self.seq_len * self.input_dim]
        x   = seq.view(batch, self.seq_len, self.input_dim)

        x       = self.input_proj(x) + self.pos_enc
        context = self.transformer(x)

        # Last token = current market understanding
        return context[:, -1, :]