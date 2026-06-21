import torch
import torch.nn as nn
import torch.nn.functional as F

class BICUBIC(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x):
        x = F.interpolate(x, (32, 128), mode="bicubic", align_corners=True)
        return x, None