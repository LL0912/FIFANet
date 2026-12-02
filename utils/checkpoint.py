import torch
import logging


def load_checkpoint(model, filename, map_location=None, strict=False, logger=None, revise_keys=None):
    """Load checkpoint from a file.

    Replicates ``mmcv.runner.load_checkpoint`` without depending on mmcv.

    Args:
        model (torch.nn.Module): Model to load weights into.
        filename (str): Path to the checkpoint file.
        map_location (str | callable, optional): Same as :func:`torch.load`.
            Defaults to None.
        strict (bool): Whether to strictly enforce that keys match. Defaults to False.
        logger (logging.Logger, optional): Logger for messages. Defaults to None.
        revise_keys (callable, optional): A function to revise state_dict keys
            before loading. Defaults to None.

    Returns:
        dict: The loaded checkpoint dict.
    """
    checkpoint = torch.load(filename, map_location=map_location)

    # Extract state_dict from checkpoint
    if isinstance(checkpoint, dict):
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif 'model' in checkpoint:
            state_dict = checkpoint['model']
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    # Strip 'module.' prefix (DDP wrapper compatibility)
    if isinstance(state_dict, dict) and any(k.startswith('module.') for k in state_dict.keys()):
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}

    if revise_keys is not None:
        state_dict = revise_keys(state_dict)

    missing, unexpected = model.load_state_dict(state_dict, strict=strict)

    if logger is not None:
        if missing:
            logger.warning(f'Missing keys: {missing}')
        if unexpected:
            logger.warning(f'Unexpected keys: {unexpected}')

    return checkpoint
