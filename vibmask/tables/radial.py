"""Optional Mfeat predictor with one trainable layer of radial basis functions.

The centers are initialized from masked training rows. Treat these checkpoints
as sensitive for private data, even after neural fine-tuning.
"""

import numpy as np
import torch
from scipy.linalg import solve
from torch import nn


class RadialHead(nn.Module):
    def __init__(self, d, n, classes):
        super().__init__()
        self.centers = nn.Parameter(torch.zeros(n, d))
        self.log_width = nn.Parameter(torch.tensor(0.0))
        self.readout = nn.Linear(n, classes)
        self.register_buffer("gain", torch.ones(d))

    def forward(self, selected):
        z = selected * self.gain
        c = self.centers
        square = z.square().sum(1, keepdim=True) + c.square().sum(1)
        distance = (square - 2 * (z @ c.T)).clamp_min(0)
        return self.readout(torch.exp(-distance * self.log_width.exp()))

    @torch.no_grad()
    def initialize(self, selected, labels, gain, bandwidth, reg):
        z = np.asarray(selected * gain, dtype=np.float64)
        t = (z * z).sum(1)
        dist = (t[:, None] + t - 2 * z @ z.T).clip(0)
        rate = bandwidth / max(dist.mean(), 1.0e-6)
        k = np.exp(-dist * rate)
        k.flat[:: len(z) + 1] += reg
        y = np.eye(self.readout.out_features)[labels]
        # Center each target across classes. This removes a common logit offset.
        coef = solve(k, y - y.mean(1, keepdims=True), assume_a="pos", overwrite_a=True)
        self.gain.copy_(torch.tensor(gain))
        self.centers.copy_(torch.tensor(z))
        self.log_width.fill_(np.log(rate))
        self.readout.weight.copy_(torch.tensor(8.0 * coef.T))
        self.readout.bias.zero_()
