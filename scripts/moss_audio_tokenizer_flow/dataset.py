from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.utils.data._utils.collate import default_collate

try:
    from scripts.moss_audio_tokenizer_flow.audio import load_audio
except ModuleNotFoundError:
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from scripts.moss_audio_tokenizer_flow.audio import load_audio


AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aif", ".aiff"}


def _audio_files(root: str | Path) -> list[Path]:
    root = Path(root)
    return [p for p in sorted(root.rglob("*")) if p.is_file() and p.suffix.lower() in AUDIO_EXTS]


def _coarse_key(path: Path) -> str:
    stem = path.stem
    for suffix in ("_recon", "_moss_recon", "_coarse", "_reconstructed"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    return stem


def build_pair_manifest(clean_dir: str, coarse_dir: str, output_jsonl: str) -> int:
    clean = {p.stem: p for p in _audio_files(clean_dir)}
    coarse = {_coarse_key(p): p for p in _audio_files(coarse_dir)}
    keys = sorted(set(clean) & set(coarse))
    out = Path(output_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for key in keys:
            row = {
                "id": key,
                "clean_path": str(clean[key].absolute()),
                "coarse_path": str(coarse[key].absolute()),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(keys)


def _manifest_repo_root(manifest_path: Path) -> Path:
    """Best-effort repo root for old manifests that stored repo-relative paths."""
    marker = "scripts/moss_audio_tokenizer_flow/dataset.py"
    for parent in [manifest_path.parent, *manifest_path.parents]:
        if (parent / marker).is_file():
            return parent
    return Path.cwd()


def _abspath_from_manifest(path: str, manifest_path: Path) -> str:
    p = Path(path).expanduser()
    if p.is_absolute():
        return str(p.absolute())

    candidates = [
        _manifest_repo_root(manifest_path) / p,
        Path.cwd() / p,
        manifest_path.parent / p,
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate.absolute())
    return str(candidates[0].absolute())


def _normalize_manifest_row_paths(row: dict, manifest_path: Path) -> dict:
    row = dict(row)
    row["clean_path"] = _abspath_from_manifest(row["clean_path"], manifest_path)
    row["coarse_path"] = _abspath_from_manifest(row["coarse_path"], manifest_path)
    return row


class MossAudioTokenizerFlowDataset(Dataset):
    """Paired coarse->clean waveform crops for FlowDec-style flow matching.

    When ``num_crops > 1``, each item decodes a clean/coarse pair once and
    returns multiple aligned non-overlapping crops as ``[num_crops, C, T]``.
    """

    def __init__(
        self,
        manifest_path: str | None = None,
        clean_dir: str | None = None,
        coarse_dir: str | None = None,
        sample_rate: int = 48000,
        audio_length: int = 65280,
        channels: int = 1,
        random_crop: bool = True,
        num_crops: int = 1,
        dataset_length: int | None = None,
    ):
        self.manifest_path = manifest_path
        self.clean_dir = clean_dir
        self.coarse_dir = coarse_dir
        self.sample_rate = sample_rate
        self.audio_length = audio_length
        self.channels = channels
        self.random_crop = random_crop
        self.num_crops = max(int(num_crops), 1)
        self.dataset_length = None if dataset_length is None else max(int(dataset_length), 1)
        self.refresh_filenames()

    @property
    def filenames(self) -> list[str]:
        return [row["id"] for row in self.items]

    def refresh_filenames(self) -> None:
        if self.manifest_path is not None:
            manifest_path = Path(self.manifest_path).expanduser().absolute()
            with manifest_path.open("r", encoding="utf-8") as f:
                self.items = [
                    _normalize_manifest_row_paths(json.loads(line), manifest_path)
                    for line in f
                    if line.strip()
                ]
        else:
            if self.clean_dir is None or self.coarse_dir is None:
                raise ValueError("Pass either manifest_path or both clean_dir and coarse_dir.")
            clean = {p.stem: p for p in _audio_files(self.clean_dir)}
            coarse = {_coarse_key(p): p for p in _audio_files(self.coarse_dir)}
            self.items = [
                {
                    "id": key,
                    "clean_path": str(clean[key].absolute()),
                    "coarse_path": str(coarse[key].absolute()),
                }
                for key in sorted(set(clean) & set(coarse))
            ]
        if not self.items:
            raise RuntimeError("No matched coarse/clean audio pairs found.")
        print(f"Found {len(self.items)} MOSS tokenizer flow pairs")

    def __len__(self) -> int:
        if self.dataset_length is not None:
            return self.dataset_length
        return len(self.items)

    def _crop_pair(self, clean: torch.Tensor, coarse: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = min(clean.shape[-1], coarse.shape[-1])
        clean, coarse = clean[..., :n], coarse[..., :n]
        if n >= self.audio_length:
            if self.random_crop:
                start = random.randint(0, n - self.audio_length)
            else:
                start = 0
            return clean[..., start : start + self.audio_length], coarse[..., start : start + self.audio_length]
        pad = self.audio_length - n
        return F.pad(clean, (0, pad)), F.pad(coarse, (0, pad))

    def _multi_crop_pair(self, clean: torch.Tensor, coarse: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = min(clean.shape[-1], coarse.shape[-1])
        clean, coarse = clean[..., :n], coarse[..., :n]
        L = self.audio_length
        if n < L:
            pad = L - n
            return F.pad(clean, (0, pad)).unsqueeze(0), F.pad(coarse, (0, pad)).unsqueeze(0)

        k = min(self.num_crops, max(n // L, 1))
        bin_size = n // k
        clean_crops = []
        coarse_crops = []
        for i in range(k):
            bin_start = i * bin_size
            max_start = bin_start + bin_size - L
            if self.random_crop and max_start > bin_start:
                start = random.randint(bin_start, max_start)
            else:
                start = bin_start
            end = start + L
            clean_crops.append(clean[..., start:end])
            coarse_crops.append(coarse[..., start:end])
        return torch.stack(clean_crops, dim=0), torch.stack(coarse_crops, dim=0)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        row = self.items[idx % len(self.items)]
        try:
            clean = load_audio(row["clean_path"], self.sample_rate, self.channels)
            coarse = load_audio(row["coarse_path"], self.sample_rate, self.channels)
            if self.num_crops > 1:
                clean, coarse = self._multi_crop_pair(clean, coarse)
            else:
                clean, coarse = self._crop_pair(clean, coarse)
            return {
                "id": row["id"],
                "clean": clean,
                "coarse": coarse,
                "clean_path": row["clean_path"],
                "coarse_path": row["coarse_path"],
            }
        except Exception as exc:
            print(f"Failed to load pair {row.get('id')}: {exc}")
            return self[random.randrange(len(self.items))]

    @staticmethod
    def collate_fn(batch: list[dict[str, torch.Tensor | str]]) -> dict[str, torch.Tensor | list[str]]:
        flat_batch: list[dict[str, torch.Tensor | str | int]] = []
        for batch_item_index, item in enumerate(batch):
            clean = item["clean"]
            coarse = item["coarse"]
            if not isinstance(clean, torch.Tensor) or not isinstance(coarse, torch.Tensor):
                raise TypeError("Expected clean/coarse to be torch.Tensor before collation.")
            if clean.dim() == 2 and coarse.dim() == 2:
                flat_batch.append(
                    {
                        **item,
                        "crop_index": 0,
                        "batch_item_index": batch_item_index,
                    }
                )
                continue
            if clean.dim() != 3 or coarse.dim() != 3:
                raise ValueError(
                    f"Expected per-item clean/coarse to have shape (C,T) or (N,C,T), got "
                    f"{tuple(clean.shape)} and {tuple(coarse.shape)}"
                )
            if clean.shape[0] != coarse.shape[0]:
                raise ValueError(
                    f"clean/coarse crop count mismatch: {tuple(clean.shape)} vs {tuple(coarse.shape)}"
                )
            for crop_index in range(int(clean.shape[0])):
                flat_batch.append(
                    {
                        **item,
                        "clean": clean[crop_index],
                        "coarse": coarse[crop_index],
                        "crop_index": crop_index,
                        "batch_item_index": batch_item_index,
                    }
                )

        collated = default_collate(flat_batch)
        for key in ("clean", "coarse"):
            audio = collated[key]
            if audio.dim() != 3:
                raise ValueError(f"Expected collated {key} to have shape (B,C,T), got {tuple(audio.shape)}")
            collated[key] = audio.contiguous()
        return collated


class _RepeatDataset(Dataset):
    def __init__(self, dataset: Dataset, repeat: int) -> None:
        if repeat < 1:
            raise ValueError("repeat must be >= 1.")
        self.dataset = dataset
        self.repeat = repeat

    def __len__(self) -> int:
        return len(self.dataset) * self.repeat

    def __getitem__(self, index: int):
        return self.dataset[index % len(self.dataset)]


class MossAudioTokenizerFlowDataModule:
    """Small train.py-compatible data module for paired coarse->clean crops."""

    def __init__(
        self,
        dataset: Dataset,
        train_batch_size: int = 4,
        num_workers: int = 8,
        pin_memory: bool = True,
        prefetch_factor: int = 2,
        persistent_workers: bool = True,
        shuffle: bool = True,
        drop_last: bool = False,
        split_seed: int = 666,
        repeat: int = 1,
    ) -> None:
        self.dataset = dataset
        self.train_batch_size = int(train_batch_size)
        self.num_workers = int(num_workers)
        self.pin_memory = bool(pin_memory)
        self.prefetch_factor = int(prefetch_factor)
        self.persistent_workers = bool(persistent_workers)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.split_seed = int(split_seed)
        self.repeat = int(repeat)
        self.train_dataset: Dataset | None = None

    def setup(self, stage: str | None = None) -> None:
        self.train_dataset = self.dataset if self.repeat == 1 else _RepeatDataset(self.dataset, self.repeat)

    def _loader_kwargs(self) -> dict:
        kwargs = {
            "num_workers": self.num_workers,
            "pin_memory": self.pin_memory,
            "collate_fn": MossAudioTokenizerFlowDataset.collate_fn,
        }
        if self.num_workers > 0:
            kwargs["prefetch_factor"] = self.prefetch_factor
            kwargs["persistent_workers"] = self.persistent_workers
        return kwargs

    def train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            self.setup()
        assert self.train_dataset is not None
        generator = torch.Generator().manual_seed(self.split_seed)
        return DataLoader(
            self.train_dataset,
            batch_size=self.train_batch_size,
            shuffle=self.shuffle,
            drop_last=self.drop_last,
            generator=generator,
            **self._loader_kwargs(),
        )


if __name__ == "__main__":
    import argparse
    from torch.utils.data import DataLoader

    parser = argparse.ArgumentParser(description="Quick test for MossAudioTokenizerFlowDataset and collate_fn.")
    parser.add_argument("--manifest_path", required=True)
    parser.add_argument("--sample_rate", type=int, default=48000)
    parser.add_argument("--audio_length", type=int, default=65536)
    parser.add_argument("--channels", type=int, default=2)
    parser.add_argument("--random_crop", action="store_true")
    parser.add_argument("--num_crops", type=int, default=8)
    parser.add_argument("--dataset_length", type=int, default=16)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=0)
    args = parser.parse_args()

    dataset = MossAudioTokenizerFlowDataset(
        manifest_path=args.manifest_path,
        sample_rate=args.sample_rate,
        audio_length=args.audio_length,
        channels=args.channels,
        random_crop=args.random_crop,
        num_crops=args.num_crops,
        dataset_length=args.dataset_length,
    )

    sample = dataset[0]
    print("single sample:")
    print("  id:", sample["id"])
    print("  clean_path:", sample["clean_path"])
    print("  coarse_path:", sample["coarse_path"])
    print("  clean shape:", tuple(sample["clean"].shape))
    print("  coarse shape:", tuple(sample["coarse"].shape))

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        collate_fn=dataset.collate_fn,
    )
    batch = next(iter(loader))
    print("\ncollated batch:")
    print("  clean shape:", tuple(batch["clean"].shape))
    print("  coarse shape:", tuple(batch["coarse"].shape))
    print("  ids[0:4]:", batch["id"][:4])
    print("  batch_item_index[0:8]:", batch["batch_item_index"][:8].tolist())
    print("  crop_index[0:8]:", batch["crop_index"][:8].tolist())
