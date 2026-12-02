
from torch import Tensor, einsum
import torch.nn.functional as F
import torch
from scipy.ndimage import distance_transform_edt as eucl_distance
import numpy as np
from typing import List
import torch.nn as nn
from scipy.ndimage import distance_transform_edt as eucl_distance

class SurfaceLoss(nn.Module):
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

def _mask_2_onehot(mask, num_classes):
    mask = mask.astype(np.int64)
    onehot = np.eye(num_classes, dtype=np.float32)[mask]  # [N, H, W, C]
    return np.transpose(onehot, (0, 3, 1, 2))


def _onehot_2dist( onehot,resolution=(1, 1)):
    #去掉第一个维度
    onehot=onehot.squeeze(0)
    K: int = len(onehot)

    res = np.zeros_like(onehot, dtype=np.float32)
    for k in range(K):
        posmask = onehot[k].astype(np.bool)

        if posmask.any():
            negmask = ~posmask
            res[k] = eucl_distance(negmask, sampling=resolution) * negmask \
                - (eucl_distance(posmask, sampling=resolution) - 1) * posmask
        # The idea is to leave blank the negative classes
        # since this is one-hot encoded, another class will supervise that pixel
    res = np.expand_dims(res, axis=0).astype(np.float32)
    return res
if __name__ == '__main__':
    criterion = SurfaceLoss(idc=[1])
    target = np.random.randint(0, 2, (1, 12,12))
    target_onehot = _mask_2_onehot(target, 2) #bs,k,h,w
    dist_maps=_onehot_2dist(target_onehot)#bs,k,h,w
    
    # print(dist_maps[0])
    # print(dist_maps[1])

    # #生成维度为n,c,h,w的随机预测值
    pred= torch.randn(2, 1, 12,12)
    dist_maps=torch.from_numpy(dist_maps)
    # # 生成维度为n,c,h,w的随机距离图
    # dist_maps = torch.randn(2, 2, 12, 12)
    loss=criterion(pred, dist_maps)
    print(loss)