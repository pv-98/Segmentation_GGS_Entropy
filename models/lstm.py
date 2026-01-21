import torch
import torch.nn as nn


class MultimodalPhysioLSTM(nn.Module):
    """
    Input: (B, T, D_ecg + D_abd + D_tho + D_acc)
    Output: (B, 1)
    """

    def __init__(self, total_feature_dim, hidden=128, layers=2):
        super().__init__()

        self.lstm = nn.LSTM(
            total_feature_dim,
            hidden,
            layers,
            batch_first=True,
            dropout=0.3
        )

        self.head = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.head(h[:, -1])
    

class MultimodalPhysioCNN(nn.Module):
    """
    Input: (B, 1, D_total)
    Output: (B, 1)
    """

    def __init__(self, total_feature_dim):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.AdaptiveAvgPool1d(1),

            nn.Flatten(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: (B, 1, D)
        return self.net(x)
