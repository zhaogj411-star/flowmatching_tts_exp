from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Dataset, SequentialSampler

from scripts.f5_tts.model.dataset import CustomDataset, DynamicBatchSampler, PairedTensorDataset, collate_fn


class F5TTSCustomDataset(CustomDataset):
    collate_fn = staticmethod(collate_fn)


class F5TTSPairedTensorDataset(PairedTensorDataset):
    collate_fn = staticmethod(collate_fn)


class _RepeatDataset(Dataset):
    collate_fn = staticmethod(collate_fn)

    def __init__(self, dataset: Dataset, repeat: int) -> None:
        if repeat < 1:
            raise ValueError("repeat must be >= 1.")
        self.dataset = dataset
        self.repeat = repeat

    def __len__(self) -> int:
        return len(self.dataset) * self.repeat

    def __getitem__(self, index: int):
        return self.dataset[index % len(self.dataset)]

    def get_frame_len(self, index: int):
        return self.dataset.get_frame_len(index % len(self.dataset))


class F5TTSDataModule:
    def __init__(
        self,
        dataset: Dataset,
        train_batch_size: int = 38400,
        batch_size_type: str = "frame",
        max_samples: int = 64,
        num_workers: int = 16,
        pin_memory: bool = True,
        prefetch_factor: int = 2,
        persistent_workers: bool = True,
        split_seed: int = 666,
        drop_residual: bool = False,
        repeat: int = 1,
    ) -> None:
        if batch_size_type not in {"frame", "sample"}:
            raise ValueError("batch_size_type must be 'frame' or 'sample'.")
        if repeat < 1:
            raise ValueError("repeat must be >= 1.")
        self.dataset = dataset
        self.train_batch_size = train_batch_size
        self.batch_size_type = batch_size_type
        self.max_samples = max_samples
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.prefetch_factor = prefetch_factor
        self.persistent_workers = persistent_workers
        self.split_seed = split_seed
        self.drop_residual = drop_residual
        self.repeat = repeat
        self.train_dataset = None

    def setup(self, stage: str | None = None) -> None:
        self.train_dataset = self.dataset if self.repeat == 1 else _RepeatDataset(self.dataset, self.repeat)

    def _loader_kwargs(self):
        kwargs = {
            "num_workers": self.num_workers,
            "pin_memory": self.pin_memory,
            "collate_fn": collate_fn,
        }
        if self.num_workers > 0:
            kwargs["prefetch_factor"] = self.prefetch_factor
            kwargs["persistent_workers"] = self.persistent_workers
        return kwargs

    def train_dataloader(self):
        if self.train_dataset is None:
            self.setup()

        if self.batch_size_type == "sample":
            generator = torch.Generator().manual_seed(self.split_seed)
            return DataLoader(
                self.train_dataset,
                batch_size=self.train_batch_size,
                shuffle=True,
                generator=generator,
                **self._loader_kwargs(),
            )

        sampler = SequentialSampler(self.train_dataset)
        batch_sampler = DynamicBatchSampler(
            sampler,
            self.train_batch_size,
            max_samples=self.max_samples,
            random_seed=self.split_seed,
            drop_residual=self.drop_residual,
        )
        return DataLoader(
            self.train_dataset,
            batch_sampler=batch_sampler,
            **self._loader_kwargs(),
        )
