from __future__ import annotations

import os

import torch
import yaml
from hydra.utils import instantiate


def remove_weightnorm(model):
    for module in model.modules():
        try:
            torch.nn.utils.remove_weight_norm(module)
        except ValueError:
            pass
    return model


def extract_state_dict(checkpoint: dict, export_ema: bool = True):
    if export_ema and "ema_model_state_dict" in checkpoint:
        return checkpoint["ema_model_state_dict"]
    if "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]
    if "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    if "module" in checkpoint:
        return checkpoint["module"]
    return checkpoint


def load_model(ckpt_path=None, config_path=None, ckpt_dir=None, export_ema: bool = True):
    if ckpt_dir is not None:
        config_path = os.path.join(ckpt_dir, "config.yaml")
        ckpt_path = os.path.join(ckpt_dir, "checkpoint.ckpt")

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if config_path is None:
        config = checkpoint["config"]
    else:
        with open(config_path, "r", encoding="utf-8") as config_file:
            config = yaml.load(config_file, Loader=yaml.FullLoader)

    model = instantiate(config)
    state_dict = extract_state_dict(checkpoint, export_ema=export_ema)
    model.load_state_dict(state_dict, strict=False)
    return model
