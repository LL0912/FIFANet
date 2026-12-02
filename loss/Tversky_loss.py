import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import LOSS_FUNCTIONS

@LOSS_FUNCTIONS.register_module()
class TverskyLoss(nn.Module):
    """Tversky Loss PyTorch
        Created by: Zhang Shuai
        Email: shuaizzz666@gmail.com
        tversky_loss = 1 - (TP + smooth) / (TP + alpha * FN + (1-alpha) * FP + smooth). TP, FN, FP represent true positive, false negative, and false positive.
    Args:
        weight: An array of shape [C,]
        predict: A float32 tensor of shape [N, C, *], for Semantic segmentation task is [N, C, H, W]
        target: A int64 tensor of shape [N, *], for Semantic segmentation task is [N, H, W]
    Return:
        tversky_loss    
    """
    def __init__(self, weight=None,alpha=0.7,beta=0.3,gamma=1):
        super().__init__()
        if weight is not None:
            weight = torch.Tensor(weight)
            self.weight = weight / torch.sum(weight) # Normalized weight
        self.smooth = 1e-5
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def forward(self, logits, target):
        """
        二分类：
            logits: [N, 1, H, W]
            target: [N, H, W] 或 [N, 1, H, W]，取值为 0/1

        多分类：
            logits: [N, C, H, W]
            target: [N, H, W]，取值为 0, 1, ..., C-1
        """
        N, C = logits.shape[:2]

        # ---------- 二分类 ----------
        if C == 1:
            probs = torch.sigmoid(logits)
            if target.ndim == 3:
                target = target.unsqueeze(1)  # [N,H,W] -> [N,1,H,W]
            target = target.float()

        # ---------- 单标签多分类 ----------
        else:
            probs = F.softmax(logits, dim=1)
            if target.ndim == 4 and target.shape[1] == 1:
                target = target[:, 0]  # [N,1,H,W] -> [N,H,W]

            target = target.long()

            target = F.one_hot(target, num_classes=C)  # [N,H,W,C]
            target = target.permute(0, 3, 1, 2).float()  # [N,C,H,W]

        # 仅在空间维度计算 TP、FP、FN
        dims = tuple(range(2, probs.ndim))  # 二维图像即 (2, 3)

        tp = (probs * target).sum(dim=dims)
        fp = (probs * (1.0 - target)).sum(dim=dims)
        fn = ((1.0 - probs) * target).sum(dim=dims)

        tversky_index = (tp + self.smooth) / (tp+ self.alpha * fp+ self.beta * fn+ self.smooth)

        focal_tversky_loss = torch.pow(1.0 - tversky_index, self.gamma)

        return focal_tversky_loss.mean()

if __name__ == '__main__':

    #生成维度为n,c,h,w的随机标签
    target = torch.randint(0, 2, (2, 1, 12,12)).long()
    #生成维度为n,c,h,w的随机预测值
    pred= torch.randn(2, 1, 12,12)
    print(pred)
    print(pred.shape, target.shape)
    criterion = TverskyLoss(weight=[1, 1])
    loss = criterion(pred, target)
    print(loss)