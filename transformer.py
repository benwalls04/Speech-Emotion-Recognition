"""
transformer.py
==============
A simple Transformer-encoder model for the speech emotion recognition challenge.

Architecture:
  - Input : Mel-spectrogram          (batch, 1, n_mels, max_frames)
  - Reshape to sequence              (batch, max_frames, n_mels)
  - Linear projection n_mels->d_model (batch, max_frames, d_model)
  - + learned positional embedding
  - N Transformer encoder layers     (batch, max_frames, d_model)
  - Mean over time                   (batch, d_model)
  - Fully connected layer            (batch, num_classes)

Unlike an LSTM, which reads frames one at a time, self-attention lets every
frame look at every other frame at once. Attention has no built-in notion of
order, so a positional embedding is added to tell the model where each frame is.
"""

import torch
import torch.nn as nn
from dataloader import N_MELS, MAX_FRAMES, EMOTION_LABELS


class SimpleTransformer(nn.Module):
    """Transformer-encoder classifier for speech emotion recognition.

    Args:
        input_size      : feature dimension per time step (default: n_mels = 64)
        d_model         : width of the transformer (default: 128)
        nhead           : number of attention heads; must divide d_model (default: 4)
        num_layers      : number of stacked encoder layers (default: 2)
        dim_feedforward : hidden size of each layer's feed-forward block (default: 256)
        dropout         : dropout inside the encoder layers (default: 0.1)
        max_frames      : sequence length, used for the positional embedding
        num_classes     : number of emotion classes (default: 6)
    """

    def __init__(self,
                 input_size=N_MELS,
                 d_model=128,
                 nhead=4,
                 num_layers=2,
                 dim_feedforward=256,
                 dropout=0.1,
                 max_frames=MAX_FRAMES,
                 num_classes=len(EMOTION_LABELS)):
        super().__init__()

        # Project each 64-dim mel frame up to the transformer width
        self.input_proj = nn.Linear(input_size, d_model)

        # One learned vector per time position
        self.pos_embedding = nn.Parameter(torch.zeros(1, max_frames, d_model))
        nn.init.normal_(self.pos_embedding, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model         = d_model,
            nhead           = nhead,
            dim_feedforward = dim_feedforward,
            dropout         = dropout,
            batch_first     = True,
            norm_first      = True,   # pre-norm: trains more stably
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(d_model)
        self.fc   = nn.Linear(d_model, num_classes)

    def forward(self, x):
        """Forward pass.

        Args:
            x : (batch, 1, n_mels, max_frames)

        Returns:
            logits : (batch, num_classes)
        """
        # (batch, 1, n_mels, max_frames) -> (batch, max_frames, n_mels)
        x = x.squeeze(1).transpose(1, 2)

        # (batch, max_frames, n_mels) -> (batch, max_frames, d_model), add positions
        x = self.input_proj(x) + self.pos_embedding[:, : x.size(1)]

        # Self-attention over all frames: (batch, max_frames, d_model)
        x = self.encoder(x)

        # Average over time: (batch, d_model)
        x = self.norm(x).mean(dim=1)

        # Output layer: (batch, num_classes)
        return self.fc(x)

    def count_parameters(self):
        """Return the total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = SimpleTransformer()
    print(model)
    print(f"\nTrainable parameters: {model.count_parameters():,}")

    dummy = torch.randn(8, 1, N_MELS, MAX_FRAMES)
    out   = model(dummy)
    print(f"\nInput shape:  {dummy.shape}")
    print(f"Output shape: {out.shape}  (expected [8, {len(EMOTION_LABELS)}])")
