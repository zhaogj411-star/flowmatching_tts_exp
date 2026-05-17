from __future__ import annotations

from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from scripts.factory import extract_state_dict


@hydra.main(version_base=None, config_path="./configs", config_name="unwrap_model")
def main(cfg: DictConfig) -> None:
    OmegaConf.resolve(cfg)

    print(f"Instantiating model <{cfg.model._target_}>")
    model = hydra.utils.instantiate(cfg.model)

    output_dir = Path(cfg.output_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    config_file_path = output_dir / "config.yaml"
    with config_file_path.open("w", encoding="utf-8") as config_file:
        OmegaConf.save(cfg.model, config_file)

    checkpoint = torch.load(cfg.experiment_ckpt_path, map_location="cpu", weights_only=False)
    state_dict = extract_state_dict(checkpoint, export_ema=cfg.export_ema)
    model.load_state_dict(state_dict, strict=False)

    ckpt_output_path = output_dir / "checkpoint.ckpt"
    torch.save({"state_dict": model.state_dict()}, ckpt_output_path)


if __name__ == "__main__":
    main()
