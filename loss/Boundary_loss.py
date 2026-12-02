from torch import Tensor, einsum
import torch.nn.functional as F
import torch
from scipy.ndimage import distance_transform_edt as eucl_distance
import numpy as np
from typing import List
import torch.nn as nn
from utils import LOSS_FUNCTIONS

@LOSS_FUNCTIONS.register_module()
class BoundaryLoss(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        # Self.idc is used to filter out some classes of the target mask. Use fancy indexing
        self.idc: List[int] = kwargs["idc"]

    def __call__(self, probs: Tensor, dist_maps: Tensor) -> Tensor:
        
        if probs.shape[1] == 1:
            pc= torch.sigmoid(probs).type(torch.float32)
            
        else:
            pred_probs = F.softmax(probs, dim=1)
            pc = pred_probs[:, self.idc, ...].type(torch.float32)

        
        dc = dist_maps[:, self.idc, ...].type(torch.float32)
        multipled = einsum("bkwh,bkwh->bkwh", pc, dc)
        loss = multipled.mean()
        return loss


