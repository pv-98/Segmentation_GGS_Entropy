# models/fused_dataset.py
import numpy as np
import torch
from torch.utils.data import Dataset

class FusedPhysioDataset(Dataset):
    def __init__(self):
        X0 = np.load("outputs/fused_class0.npy")
        X1 = np.load("outputs/fused_class1.npy")
        self.X = torch.tensor(np.vstack([X0,X1]), dtype=torch.float32)
        self.y = torch.tensor(np.concatenate([np.zeros(len(X0)), np.ones(len(X1))]), dtype=torch.float32)

    def __len__(self): return len(self.X)
    def __getitem__(self,i): return self.X[i], self.y[i]
