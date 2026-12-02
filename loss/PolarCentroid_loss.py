import torch
import torch.nn as nn
from utils import LOSS_FUNCTIONS

@LOSS_FUNCTIONS.register_module()
class PolarCentroidLoss(nn.Module):

    def __init__(self, smooth=1e-8):
        super().__init__()
        self.smooth = smooth
        self.coeff = 4.0 / (torch.pi ** 2)

    def forward(self, pred, target):

        B, C, H, W = pred.shape

        x = torch.arange(W,device=pred.device,dtype=pred.dtype) / W
        y = torch.arange(H,device=pred.device,dtype=pred.dtype) / H
        x = x.view(1, 1, 1, W)
        y = y.view(1, 1, H, 1)

        # pred_centerx = (pred * x).mean(dim=(1, 2, 3))
        # pred_centery = (pred * y).mean(dim=(1, 2, 3))
        # target_centerx = (target * x).mean(dim=(1, 2, 3))
        # target_centery = (target * y).mean(dim=(1, 2, 3))

        pred_centerx = (pred * x).sum(dim=(1, 2, 3))/(pred.sum(dim=(1, 2, 3)) + self.smooth)
        pred_centery = (pred * y).sum(dim=(1, 2, 3))/(pred.sum(dim=(1, 2, 3)) + self.smooth)
        target_centerx = (target * x).sum(dim=(1, 2, 3))/(target.sum(dim=(1, 2, 3)) + self.smooth)
        target_centery = (target * y).sum(dim=(1, 2, 3))/(target.sum(dim=(1, 2, 3)) + self.smooth)

        pred_angle = torch.atan(pred_centery /(pred_centerx + self.smooth))

        target_angle = torch.atan(target_centery /(target_centerx + self.smooth))

        angle_loss = self.coeff * (pred_angle - target_angle).pow(2)

        pred_length = torch.sqrt(pred_centerx.pow(2)+ pred_centery.pow(2)+ self.smooth)

        target_length = torch.sqrt(target_centerx.pow(2)+ target_centery.pow(2)+ self.smooth)


        length_loss = (torch.minimum(pred_length, target_length)/(torch.maximum(pred_length, target_length)+ self.smooth))

        loss = 1 - length_loss + angle_loss

        return loss.mean()
    
if __name__ == '__main__':
    criterion = PolarCentroidLoss()
    target = torch.randint(0, 2, (2, 1, 12,12)).long()
    #生成维度为n,c,h,w的随机预测值
    pred= torch.randn(2, 1, 12,12)
    loss=criterion(pred, target)
    print(loss)