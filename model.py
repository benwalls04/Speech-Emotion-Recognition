import torch
import torch.nn as nn
from dataloader import N_MELS, EMOTION_LABELS


class BiLSTM_CNN(nn.Module):
    """2-layer LSTM baseline for speech emotion recognition.

    Args:
        input_size  : feature dimension per time step (default: n_mels = 64)
        bilstm_hidden_size : number of BiLSTM hidden units per layer (default: 128)
        bilstm_num_layers  : number of stacked BiLSTM layers (default: 2)
        mlp_hidden_size : number of hidden units in the fully connected layer (default: 128)
        num_classes : number of emotion classes (default: 6)
        dropout     : dropout between LSTM layers — only applies when
                      num_layers > 1 (default: 0.0)
    """

    def __init__(self,
                 input_size=N_MELS,
                 bilstm_hidden_size=128,
                 bilstm_num_layers=2,
                 attention_hidden_dim=128,
                 fc_hidden_dim=128,
                 num_classes=len(EMOTION_LABELS),
                 dropout=0.0):
        super(BiLSTM_CNN, self).__init__()

        self.input_size  = input_size
        self.bilstm_hidden_size = bilstm_hidden_size
        self.bilstm_num_layers  = bilstm_num_layers
        self.attention_hidden_dim = attention_hidden_dim
        self.fc_hidden_dim = fc_hidden_dim
        self.num_classes = num_classes

    # ===== BiLSTM + Attention Pooling branch =====
        # shape is (batch_size, max_frames, n_mels)
        self.bilstm = nn.LSTM(
                input_size=input_size,
                hidden_size=bilstm_hidden_size,
                num_layers=bilstm_num_layers,
                batch_first=True,
                dropout=dropout if bilstm_num_layers > 1 else 0.0,
                bidirectional=True
            )
        bilstm_out_dim = bilstm_hidden_size * 2
        # uses attention pooling as defined in the paper, not an attention layer
        # shape is (Batch_size, blstm_out_dim)
        self.bilstm_attention_mlp = nn.Sequential(
            nn.Linear(bilstm_out_dim, attention_hidden_dim),
            nn.Tanh(),
            nn.Linear(attention_hidden_dim, 1)
        )

    # ===== CNN + Attention Pooling Branch =====
        # 3 Conv2d layers with (64, 128, 128) channels, ReLU, and max pooling
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=64, kernel_size=3, stride=1, padding=1 ),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1 ),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1 ),
            nn.ReLU(inplace=True),
        )
        # Attention pooling layer
        # 128 channels to 1. Shape is (batch, 128)
        self.cnn_attention_mlp = nn.Sequential(
            nn.Linear(128, attention_hidden_dim),
            nn.Tanh(),
            nn.Linear(attention_hidden_dim, 1)
        )

    # ===== Fully Connect layer =====
        # The input will be the concatenated output of both branches
        # Shape is (batch, num_classes)
        joint_dim = bilstm_out_dim + 128
        self.fc = nn.Sequential(
            nn.Linear(joint_dim, fc_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(fc_hidden_dim, num_classes)
        )

        self._init_weights()

    def _init_weights(self):
        """Xavier uniform initialisation for all weight matrices."""
        for name, param in self.named_parameters():
            if "weight" in name and param.ndim >= 2:
                nn.init.xavier_uniform_(param)
            elif "bias" in name:
                nn.init.zeros_(param)

    def _attention_pooling(self, x: torch.Tensor, attention_module: nn.Module) -> torch.Tensor:
        # expected x shape is (batch, num_elements, feature_dim)
        attention_scores = attention_module(x).squeeze(-1)
        weights = torch.softmax(attention_scores, dim=1)
        return torch.sum(x * weights.unsqueeze(-1), dim=1)

    def forward(self, x):
        """Forward pass.

        Args:
            x : (batch, 1, n_mels, max_frames)

        Returns:
            logits : (batch, num_classes)
        """
        cnn_out = self.cnn(x) #(batch, channels, height, width)
        # need to reshape the output so it matches the expected input shape for the attention pooling layer (batch, num_elements, feature_dim):
        batch, channels, height, width = cnn_out.shape
        cnn_tokens = cnn_out.view(batch, channels, height * width).transpose(1, 2) # (Batch, height*width = num_elements, 128)
        # now we can do the attention pooling:
        cnn_features = self._attention_pooling(cnn_tokens, self.cnn_attention_mlp)

        # (batch, 1, n_mels, max_frames) -> (batch, max_frames, n_mels)
        x = x.squeeze(1).transpose(1, 2)
        bilstm_out, _ = self.bilstm(x) # (batch, max_frames, 2 * bilstm_hidden_size)
        # perform attention pooling:
        bilstm_features = self._attention_pooling(bilstm_out, self.bilstm_attention_mlp)

        # join the outputs of both branches and feed into the fully connected network to get logits:
        joint_features = torch.cat((bilstm_features, cnn_features), dim=1)
        logits = self.fc(joint_features)

        return logits

    def count_parameters(self):
        """Return the total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = BiLSTM_CNN()
    print(model)
    print(f"\nTrainable parameters: {model.count_parameters():,}")

    from dataloader import MAX_FRAMES
    dummy = torch.randn(8, 1, N_MELS, MAX_FRAMES)
    out   = model(dummy)
    print(f"\nInput shape:  {dummy.shape}")
    print(f"Output shape: {out.shape}  (expected [8, {len(EMOTION_LABELS)}])")