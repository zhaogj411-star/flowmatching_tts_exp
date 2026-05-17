from __future__ import annotations

import warnings
import os

warnings.filterwarnings(
    "ignore",
    message=r"The pynvml package is deprecated",
    category=FutureWarning,
)

import hydra
import torch
from omegaconf import DictConfig, OmegaConf


def _is_main_process() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def _print_main(message: str) -> None:
    if _is_main_process():
        print(message)


def _set_seed(seed: int | None) -> None:
    if seed is None:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@hydra.main(version_base=None, config_path="./configs", config_name="train")
def main(cfg: DictConfig) -> None:
    OmegaConf.resolve(cfg)
    _set_seed(cfg.get("seed"))

    _print_main(f"Instantiating data module <{cfg.data._target_}>")
    data = hydra.utils.instantiate(cfg.data)
    data.setup()

    _print_main(f"Instantiating model <{cfg.model._target_}>")
    model = hydra.utils.instantiate(cfg.model)

    if cfg.get("pretrain_ckpt_path") is not None:
        model_state_dict = torch.load(cfg.pretrain_ckpt_path, map_location="cpu", weights_only=False)["state_dict"]
        missing_keys = []
        for name, param in model.named_parameters():
            if name in model_state_dict and param.shape == model_state_dict[name].shape:
                param.data.copy_(model_state_dict[name])
            else:
                missing_keys.append(name)
        _print_main(f"加载预训练模型权重，跳过了 {len(missing_keys)} 个不匹配的参数")

    _print_main(f"Instantiating accelerate trainer <{cfg.wrapper._target_}>")
    runner = hydra.utils.instantiate(
        cfg.wrapper,
        model=model,
        output_dir=cfg.paths.output_dir,
        project_name=cfg.project_name,
        trainer_cfg=cfg.trainer,
        logger_cfg=cfg.logger,
        checkpoint_every_n_train_steps=cfg.checkpoint_every_n_train_steps,
        resume_from_ckpt=cfg.resume_from_ckpt,
    )

    _print_main("Starting Accelerate training!")
    runner.train(data, cfg=cfg)


if __name__ == "__main__":
    main()
