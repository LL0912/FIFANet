from utils import LR_SCHEDULER, build_from_cfg
import torch
from timm.scheduler.cosine_lr import CosineLRScheduler 
from torch.optim.lr_scheduler import LambdaLR
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.optim.lr_scheduler import MultiStepLR
LR_SCHEDULER.register_module(module=torch.optim.lr_scheduler.ExponentialLR)
LR_SCHEDULER.register_module(module=torch.optim.lr_scheduler.StepLR)
LR_SCHEDULER.register_module(module=CosineLRScheduler)
LR_SCHEDULER.register_module(module=LambdaLR)
LR_SCHEDULER.register_module(module=ReduceLROnPlateau)
LR_SCHEDULER.register_module(module=CosineAnnealingLR)
LR_SCHEDULER.register_module(module=MultiStepLR)


def build_lr_scheduler(cfg):
    return build_from_cfg(cfg, LR_SCHEDULER,recursive=True)