"""Ordered soft boundaries use visible color only, with no latent bypass."""
import torch
from torch import nn
from torch.nn import functional as F


class OrderedColorConcept(nn.Module):
    def __init__(self):
        super().__init__()
        self.parameters_raw=nn.Parameter(torch.tensor([-1.0986123,.6931472]))
    def boundaries(self):
        low=self.parameters_raw[0].sigmoid()
        high=low+(1-low)*self.parameters_raw[1].sigmoid()
        return low,high
    def forward(self,objects):
        low,high=self.boundaries()
        color=objects[...,0]
        a=torch.sigmoid((color-low)/.03); b=torch.sigmoid((color-high)/.03)
        categorical=torch.cat([F.one_hot(objects[...,i].long(),3).float() for i in (1,2,3)],-1)
        return torch.cat([torch.stack([1-a,a-b,b],-1),categorical],-1)
