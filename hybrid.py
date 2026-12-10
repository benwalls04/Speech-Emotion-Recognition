import torch
import torch.nn as nn
from dataloader import N_MELS, EMOTION_LABELS

class HybridCNNLSTM(nn.Module):
    def __init__(self,
                 input_size=N_MELS,
                 hidden_size=128,
                 num_layers=2,
                 num_classes=len(EMOTION_LABELS),
                 dropout=0.0):
        super(HybridCNNLSTM, self).__init__()

        self.input_size  = input_size
        self.hidden_size = hidden_size
        self.num_layers  = num_layers
        self.num_classes = num_classes

        def conv_block(in_channels, out_channels, pool):
            return nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ELU(),
                nn.MaxPool2d(pool)
            )

        self.cnn = nn.Sequential(
            conv_block(1,   32, (2, 2)),
            conv_block(32,  64, (2, 2)),
            conv_block(64, 128, (2, 1)),
        )

        # flattened size after CNN layers -> input LSTM size
        self.proj = nn.Linear(128 * 8, 256)

        self.lstm = nn.LSTM(
            input_size  = 256,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            bidirectional = True,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )

        self.pool_dropout = nn.Dropout(dropout)

        # self.fc = nn.Linear(hidden_size, num_classes)
        self.fc = nn.Linear(hidden_size * 2, num_classes) # *2 for bidirectional

        self._init_weights()

    def _init_weights(self):
        """Xavier uniform initialisation for all weight matrices."""
        for name, param in self.named_parameters():
            if "weight" in name and param.dim() >= 2:
                nn.init.xavier_uniform_(param)
            elif "bias" in name:
                nn.init.zeros_(param)

    def forward(self, x):
        """Forward pass."""
        # x: (B, 1, n_mels=64, frames=300)
        x = self.cnn(x)                                   # (B, 128, 8, 75)
        B, C, F, T = x.shape
        x = x.permute(0, 3, 1, 2).reshape(B, T, C * F)    # (B, 75, 1024)
        x = self.proj(x)                                  # (B, 75, 256)

        lstm_out, _ = self.lstm(x)                        # (B, 75, hidden * 2)

        # Take the last time step: (B, hidden)
        # last_out = lstm_out[:, -1, :]
        # logits = self.fc(last_out)

        # Mean pooling over time: (B, hidden * 2)
        pooled = lstm_out.mean(dim=1)

        # Output layer: (B, num_classes)
        logits = self.fc(self.pool_dropout(pooled))

        return logits

    def count_parameters(self):
        """Return the total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = HybridCNNLSTM()
    print(model)
    print(f"\nTrainable parameters: {model.count_parameters():,}")

    from dataloader import MAX_FRAMES
    dummy = torch.randn(8, 1, N_MELS, MAX_FRAMES)
    out   = model(dummy)
    print(f"\nInput shape:  {dummy.shape}")
    print(f"Output shape: {out.shape}  (expected [8, {len(EMOTION_LABELS)}])")