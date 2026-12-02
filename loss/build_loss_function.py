from utils import LOSS_FUNCTIONS, build_from_cfg
import torch

LOSS_FUNCTIONS.register_module(module=torch.nn.CrossEntropyLoss)
LOSS_FUNCTIONS.register_module(module=torch.nn.BCELoss)
LOSS_FUNCTIONS.register_module(module=torch.nn.MSELoss)
LOSS_FUNCTIONS.register_module(module=torch.nn.BCEWithLogitsLoss)

def build_loss_function(**cfg):
    return [build_from_cfg(v, LOSS_FUNCTIONS) for v in cfg.values()]

