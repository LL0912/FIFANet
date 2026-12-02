from utils import TRAINER, build_from_cfg



def build_trainer(cfg):
    return build_from_cfg(cfg['trainer'], TRAINER)
