import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import LOSS_FUNCTIONS

@LOSS_FUNCTIONS.register_module()
class DiceLoss(nn.Module):
    """Dice Loss PyTorch
        Created by: Zhang Shuai
        Email: shuaizzz666@gmail.com
        dice_loss = 1 - 2*p*t / (p^2 + t^2). p and t represent predict and target.
    Args:
        weight: An array of shape [C,]
        predict: A float32 tensor of shape [N, C, *], for Semantic segmentation task is [N, C, H, W]
        target: A int64 tensor of shape [N, *], for Semantic segmentation task is [N, H, W]
    Return:
        diceloss
    """
    def __init__(self, weight=None):
        super(DiceLoss, self).__init__()
        if weight is not None:
            weight = torch.Tensor(weight)
            self.weight = weight / torch.sum(weight) # Normalized weight
        self.smooth = 1e-5

    def forward(self, predict, target):
       
        N, C = predict.size()[:2]
        predict = predict.view(N, C, -1) # (N, C, *)
        target = target.view(N, 1, -1) # (N, 1, *)

        if C>1:
            predict = F.softmax(predict, dim=1) # (N, C, *) ==> (N, C, *)
            target_onehot = torch.zeros(predict.size())
            target_onehot.scatter_(1, target, 1)
        else:
            # For binary segmentation, target is 0 or 1, and predict is the probability of being 1. So we can directly calculate the dice loss without converting target to one-hot vector.
            predict = F.sigmoid(predict)
            target_onehot = target.float() # (N, 1, *)

       
        intersection = torch.sum(predict * target_onehot, dim=2)  # (N, C)
        union = torch.sum(predict.pow(2), dim=2) + torch.sum(target_onehot, dim=2)  # (N, C)
        ## p^2 + t^2 >= 2*p*t, target_onehot^2 == target_onehot
        dice_coef = (2 * intersection + self.smooth) / (union + self.smooth)  # (N, C)

        if hasattr(self, 'weight'):
            if self.weight.type() != predict.type():
                self.weight = self.weight.type_as(predict)
                dice_coef = dice_coef * self.weight * C  # (N, C)
        dice_loss = 1 - torch.mean(dice_coef)  # 1

        return dice_loss
    
if __name__ == '__main__':

    #生成维度为n,c,h,w的随机标签
    target = torch.randint(0, 2, (2, 1, 12,12)).long()
    #生成维度为n,c,h,w的随机预测值
    pred= torch.randn(2, 1, 12,12)
    print(pred)
    print(pred.shape, target.shape)
    criterion = DiceLoss(weight=[1, 1])
    loss = criterion(pred, target)
    print(loss)