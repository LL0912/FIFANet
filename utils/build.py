import inspect
from typing import Any


def _build_nested_params(value, registry, inherited_params=None):
    if isinstance(value, dict):
        if "type" in value and registry.get(value["type"]) is not None:
            nested_cfg = value.copy()
            nested_params = nested_cfg.get("params", {}).copy()

            if inherited_params and "optimizer" in inherited_params:
                nested_params.setdefault("optimizer", inherited_params["optimizer"])

            nested_cfg["params"] = nested_params
            return build_from_cfg(
                nested_cfg,
                registry,
                recursive=True,
                inherited_params=inherited_params,
            )

        return {
            key: _build_nested_params(item, registry, inherited_params)
            for key, item in value.items()
        }

    if isinstance(value, list):
        return [
            _build_nested_params(item, registry, inherited_params)
            for item in value
        ]

    if isinstance(value, tuple):
        return tuple(
            _build_nested_params(item, registry, inherited_params)
            for item in value
        )

    return value

def build_from_cfg(cfg: dict, registry: Any, recursive=False, inherited_params=None) -> Any:
    """
    Build an object from `cfg` dict and `registry` dict.
    """
    assert isinstance(cfg, dict), f"cfg must be a dict, got {type(cfg)}"
    if 'type' not in cfg:
        raise KeyError(f'`cfg` or must contain the key "type", but got {type(registry)}')

    cfg = cfg.copy()
    obj_type = cfg.pop("type")


    if isinstance(obj_type, str):# 从注册表中获取类
        obj_cls = registry.get(obj_type)
        if obj_cls is None:
            raise KeyError(f'{obj_type} is not in the {registry.name} registry')
    elif inspect.isclass(obj_type):# 直接使用传入的类
        obj_cls = obj_type
    else:
        raise TypeError(f'type must be a str or valid type, but got {type(obj_type)}')

    if hasattr(obj_cls, 'from_config') and inspect.ismethod(getattr(obj_cls, 'from_config')):
        constructor_args = obj_cls.from_config(cfg)
    else:
        # 直接使用 params 构造
        constructor_args = cfg.get("params", {}).copy()

    if inherited_params and "optimizer" in inherited_params:
        constructor_args.setdefault("optimizer", inherited_params["optimizer"])

    if recursive:
        constructor_args = _build_nested_params(
            constructor_args,
            registry,
            inherited_params=constructor_args,
        )

    return obj_cls(**constructor_args)

