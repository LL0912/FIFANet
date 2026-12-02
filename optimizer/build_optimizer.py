from utils import OPTIMIZERS, build_from_cfg
import torch

OPTIMIZERS.register_module(module=torch.optim.SGD)
OPTIMIZERS.register_module(module=torch.optim.Adam)
OPTIMIZERS.register_module(module=torch.optim.AdamW)
OPTIMIZERS.register_module(module=torch.optim.Adagrad)


def build_optimizer(cfg):
    return build_from_cfg(cfg, OPTIMIZERS, recursive=True)
