from utils import MODELS, build_from_cfg

def build_model(cfg):
    return build_from_cfg(cfg, MODELS)


