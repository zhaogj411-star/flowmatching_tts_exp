from __future__ import annotations

import io
import json
import os
import random
import tarfile
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset, IterableDataset, Sampler, get_worker_info
from tqdm import tqdm


def _show_progress() -> bool:
    return int(os.environ.get("LOCAL_RANK", "0")) == 0


def _load_datasets_package():
    try:
        from datasets import Dataset as Dataset_
        from datasets import load_from_disk
    except ImportError as exc:
        raise ImportError("Install the 'datasets' package to use F5TTSCustomDataset Arrow inputs.") from exc
    return Dataset_, load_from_disk


def _to_tensor(value: Any) -> torch.Tensor:
    if torch.is_tensor(value):
        return value.detach().clone()
    return torch.tensor(value)


def _feature_time_major(feature: torch.Tensor, *, feature_dim: int | None = None) -> torch.Tensor:
    feature = _to_tensor(feature).float()
    if feature.ndim == 3 and feature.shape[0] == 1:
        feature = feature.squeeze(0)
    if feature.ndim != 2:
        raise ValueError(f"Expected feature [T,C] or [C,T], got {tuple(feature.shape)}")
    if feature_dim is not None:
        if feature.shape[-1] == feature_dim:
            return feature.contiguous()
        if feature.shape[0] == feature_dim:
            return feature.transpose(0, 1).contiguous()
    # Repository precomputed features are usually [C, T]; text embeddings are [T, D].
    if feature.shape[0] <= feature.shape[1]:
        return feature.transpose(0, 1).contiguous()
    return feature.contiguous()


def _first_existing(row: dict[str, Any], names: tuple[str, ...]) -> Any:
    for name in names:
        if name in row and row[name] is not None:
            return row[name]
    raise KeyError(f"None of the fields exist in row: {names}")


def _torch_load_bytes(data: bytes) -> Any:
    try:
        return torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(io.BytesIO(data), map_location="cpu")


def _scalar_int(value: Any, default: int = 0) -> int:
    if value is None:
        return int(default)
    if torch.is_tensor(value):
        return int(value.reshape(-1)[0].item())
    return int(value)


def _normalize_feature(feature: torch.Tensor, mean: Any, std: Any) -> torch.Tensor:
    mean_tensor = torch.as_tensor(mean, dtype=feature.dtype)
    std_tensor = torch.as_tensor(std, dtype=feature.dtype)
    if torch.any(std_tensor <= 0):
        raise ValueError("std_scale must be > 0.")
    if mean_tensor.numel() > 1:
        mean_tensor = mean_tensor.view(1, -1)
    if std_tensor.numel() > 1:
        std_tensor = std_tensor.view(1, -1)
    return (feature - mean_tensor) / std_tensor


def _as_name_list(value: str | list[str] | tuple[str, ...] | None) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        names = [item.strip() for item in value.split(",")]
        return [item for item in names if item]
    return [str(item) for item in value]


def _distributed_rank_world() -> tuple[int, int]:
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        rank = int(torch.distributed.get_rank())
        world_size = int(torch.distributed.get_world_size())
    return rank, max(1, world_size)


def _split_wds_member_name(name: str) -> tuple[str, str] | None:
    base = Path(name).name
    if "." not in base:
        return None
    key, field = base.split(".", 1)
    return key, field


class CustomDataset(Dataset):
    def __init__(
        self,
        data_path: str,
        audio_type: str = "raw",
        target_sample_rate=24_000,
        hop_length=256,
        n_mel_channels=100,
        n_fft=1024,
        win_length=1024,
        mel_spec_type="vocos",
        preprocessed_mel=False,
        preprocessed_audio: bool | None = None,
        feature_dim: int | None = None,
        audio_codec: Any | None = None,
        min_duration: float = 0.3,
        max_duration: float = 30.0,
        **_: Any,
    ):
        self.data_path = Path(data_path)
        self.audio_type = audio_type
        if audio_codec is not None:
            raise ValueError("Do not pass audio_codec to Dataset. Put codec instances on the wrapper side.")
        self.target_sample_rate = int(target_sample_rate)
        self.hop_length = int(hop_length)
        self.feature_dim = int(feature_dim or n_mel_channels)
        self.preprocessed_audio = bool(preprocessed_mel) if preprocessed_audio is None else bool(preprocessed_audio)
        if audio_type in {"mel", "audio", "features", "latent"}:
            self.preprocessed_audio = True
        self.min_duration = float(min_duration)
        self.max_duration = float(max_duration)

        Dataset_, load_from_disk = _load_datasets_package()
        if audio_type == "raw":
            try:
                self.data = load_from_disk(str(self.data_path / "raw"))
            except Exception:  # noqa: BLE001
                self.data = Dataset_.from_file(str(self.data_path / "raw.arrow"))
        elif audio_type == "mel":
            self.data = Dataset_.from_file(str(self.data_path / "mel.arrow"))
        elif audio_type in {"audio", "features", "latent"}:
            self.data = Dataset_.from_file(str(self.data_path / f"{audio_type}.arrow"))
        else:
            raise ValueError(f"Unsupported audio_type: {audio_type}")

        duration_path = self.data_path / "duration.json"
        if duration_path.is_file():
            with duration_path.open("r", encoding="utf-8") as f:
                data_dict = json.load(f)
            self.durations = data_dict.get("duration")
        else:
            self.durations = None
        self._resamplers: dict[int, torch.nn.Module] = {}

    def get_frame_len(self, index):
        source_index = index % len(self.data)
        if self.durations is not None:
            return self.durations[source_index] * self.target_sample_rate / self.hop_length
        row = self.data[source_index]
        return row.get("duration", 1.0) * self.target_sample_rate / self.hop_length

    def __len__(self):
        return len(self.data)

    def _load_raw_audio(self, row: dict[str, Any]) -> tuple[torch.Tensor, int]:
        audio_path = row["audio_path"]
        wav, source_sample_rate = torchaudio.load(audio_path)
        if wav.shape[0] > 1:
            wav = torch.mean(wav, dim=0, keepdim=True)
        if source_sample_rate != self.target_sample_rate:
            if source_sample_rate not in self._resamplers:
                self._resamplers[source_sample_rate] = torchaudio.transforms.Resample(
                    source_sample_rate,
                    self.target_sample_rate,
                )
            wav = self._resamplers[source_sample_rate](wav)
        wav = wav.squeeze(0).contiguous().float()
        return wav, int(wav.shape[-1])

    def _load_audio_features(self, row: dict[str, Any]) -> tuple[torch.Tensor, int]:
        if self.preprocessed_audio:
            feature = _first_existing(row, ("audio", "audio_features", "latent", "mel_spec"))
            audio = _feature_time_major(feature, feature_dim=self.feature_dim)
            return audio, int(audio.shape[0])

        return self._load_raw_audio(row)

    def __getitem__(self, index):
        while True:
            row = self.data[index]
            text = row["text"]
            duration = float(row.get("duration", 1.0))
            if self.min_duration <= duration <= self.max_duration:
                break
            index = (index + 1) % len(self.data)

        audio, audio_len = self._load_audio_features(row)
        return {
            "audio": audio,
            "audio_lengths": torch.tensor(audio_len, dtype=torch.long),
            "text": text,
        }


class PairedTensorDataset(Dataset):
    """Dataset for .pt exports with latent + text_embedding.

    It reads a JSONL index. Each
    sample .pt is expected to contain latent [C,T], text_embedding [T,D], and
    valid token counts.
    """

    def __init__(
        self,
        data_path: str,
        index_file: str = "index.jsonl",
        audio_key: str = "latent",
        text_key: str = "text_embedding",
        audio_length_key: str = "valid_num_latent_tokens",
        text_length_key: str = "valid_num_text_tokens",
        feature_dim: int | None = 128,
        default_frame_len: int = 1500,
        scan_lengths: bool = False,
        **_: Any,
    ) -> None:
        self.data_path = Path(data_path)
        self.index_path = self.data_path / index_file
        self.audio_key = audio_key
        self.text_key = text_key
        self.audio_length_key = audio_length_key
        self.text_length_key = text_length_key
        self.feature_dim = feature_dim
        self.default_frame_len = int(default_frame_len)
        self.samples = self._load_index()
        if scan_lengths:
            for sample in tqdm(self.samples, desc="Scanning paired tensor lengths", disable=not _show_progress()):
                item = self._load_pt(sample["path"])
                sample["frame_len"] = int(item.get(self.audio_length_key, self.default_frame_len))

    def _load_index(self) -> list[dict[str, Any]]:
        if self.index_path.is_file():
            samples = []
            with self.index_path.open("r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if row.get("record_type") != "sample" or not row.get("pt_path"):
                        continue
                    samples.append({"path": self.data_path / row["pt_path"], "frame_len": self.default_frame_len})
            return samples
        return [{"path": path, "frame_len": self.default_frame_len} for path in sorted(self.data_path.rglob("*.pt"))]

    def _load_pt(self, path: Path) -> dict[str, Any]:
        try:
            return torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            return torch.load(path, map_location="cpu")

    def __len__(self) -> int:
        return len(self.samples)

    def get_frame_len(self, index: int) -> int:
        return int(self.samples[index % len(self.samples)].get("frame_len", self.default_frame_len))

    def __getitem__(self, index: int):
        sample = self.samples[index]
        item = self._load_pt(sample["path"])
        audio_len = int(item.get(self.audio_length_key, sample.get("frame_len", self.default_frame_len)))
        text_len = int(item.get(self.text_length_key, 0))
        audio = _feature_time_major(item[self.audio_key], feature_dim=self.feature_dim)[:audio_len]
        text = _to_tensor(item[self.text_key]).float()
        if text.ndim == 3 and text.shape[0] == 1:
            text = text.squeeze(0)
        if text.ndim != 2:
            raise ValueError(f"Expected text embedding [T,D], got {tuple(text.shape)} from {sample['path']}")
        if text_len <= 0:
            text_len = int(text.shape[0])
        text = text[:text_len].contiguous()
        return {
            "audio": audio.contiguous(),
            "audio_lengths": torch.tensor(int(audio.shape[0]), dtype=torch.long),
            "text": text,
            "text_lengths": torch.tensor(text_len, dtype=torch.long),
            "prompt": item.get("prompt", ""),
            "audio_path": item.get("audio_path", ""),
        }


class PairedWebDataset(IterableDataset):
    """Stream paired latent/text tensors from AudioDiT-style WebDataset shards.

    The expected shard members are written by ``prepare_paired_from_export.py``:
    ``latent.pth`` [C,T], ``valid_latent_tokens.pth``, ``text.pth`` [T,D],
    ``valid_text_tokens.pth``, and ``json`` metadata.
    """

    handles_distributed_sharding = True

    def __init__(
        self,
        data_path: str,
        split_names: str | list[str] | tuple[str, ...] | None = None,
        shard_glob: str | None = None,
        feature_dim: int | None = 128,
        text_dim: int | None = 768,
        normalize_audio: bool = True,
        mean_scale: float | list[float] | torch.Tensor = 0.0,
        std_scale: float | list[float] | torch.Tensor = 1.0,
        seed: int = 666,
        shuffle_shards: bool = True,
        repeat: int = 1,
        dataset_length: int | None = None,
        samples_per_shard: int = 10_000,
        max_shards: int | None = None,
        max_samples: int | None = None,
        min_audio_frames: int = 1,
        max_audio_frames: int | None = None,
        skip_errors: bool = True,
        **_: Any,
    ) -> None:
        self.data_path = Path(data_path)
        self.split_names = _as_name_list(split_names)
        self.shard_glob = shard_glob
        self.feature_dim = None if feature_dim is None else int(feature_dim)
        self.text_dim = None if text_dim is None else int(text_dim)
        self.normalize_audio = bool(normalize_audio)
        self.mean_scale = mean_scale
        self.std_scale = std_scale
        self.seed = int(seed)
        self.shuffle_shards = bool(shuffle_shards)
        self.repeat = max(1, int(repeat))
        self.samples_per_shard = max(1, int(samples_per_shard))
        self.max_samples = None if max_samples is None else max(1, int(max_samples))
        self._use_done_length = max_shards is None and self.max_samples is None
        self.min_audio_frames = max(1, int(min_audio_frames))
        self.max_audio_frames = None if max_audio_frames is None else max(1, int(max_audio_frames))
        self.skip_errors = bool(skip_errors)
        self.epoch = 0
        self.rank_batch_size: int | None = None

        self.shards = self._discover_shards()
        if max_shards is not None:
            self.shards = self.shards[: max(1, int(max_shards))]
        if not self.shards:
            raise FileNotFoundError(f"No WebDataset tar shards found under {self.data_path}")

        self.total_samples = self._infer_total_samples(dataset_length)

    def _discover_shards(self) -> list[Path]:
        if self.data_path.is_file():
            if self.data_path.suffix == ".tar":
                return [self.data_path]
            with self.data_path.open("r", encoding="utf-8") as f:
                return sorted(Path(line.strip()) for line in f if line.strip())

        roots = [self.data_path / name for name in self.split_names] if self.split_names else [self.data_path]
        shards: list[Path] = []
        for root in roots:
            if not root.exists():
                continue
            if self.shard_glob:
                shards.extend(path for path in root.glob(self.shard_glob) if path.is_file())
            else:
                shards.extend(path for path in root.glob("*.tar") if path.is_file())
                shards.extend(path for path in root.glob("*/*.tar") if path.is_file())
        return sorted(set(shards))

    def _infer_total_samples(self, dataset_length: int | None) -> int:
        if dataset_length is not None:
            return max(1, int(dataset_length))
        if self.max_samples is not None:
            return self.max_samples * self.repeat

        total = 0
        for parent in sorted({path.parent for path in self.shards}):
            for done_path in parent.glob("*.done"):
                try:
                    total += int(json.loads(done_path.read_text(encoding="utf-8")).get("written", 0))
                except Exception:
                    continue

        if total > 0 and self._use_done_length:
            return total * self.repeat

        return len(self.shards) * self.samples_per_shard * self.repeat

    def __len__(self) -> int:
        _, world_size = _distributed_rank_world()
        return self._process_sample_limit(world_size)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def set_rank_batch_size(self, batch_size: int) -> None:
        self.rank_batch_size = max(1, int(batch_size))

    def _process_sample_limit(self, world_size: int) -> int:
        limit = max(1, self.total_samples // max(1, int(world_size)))
        if self.rank_batch_size is not None and limit >= self.rank_batch_size:
            limit = (limit // self.rank_batch_size) * self.rank_batch_size
        return max(1, limit)

    def _ordered_shards(self, repeat_idx: int) -> list[Path]:
        shards = list(self.shards)
        if self.shuffle_shards:
            rng = random.Random(self.seed + self.epoch * 1_000_003 + repeat_idx)
            rng.shuffle(shards)
        return shards

    def _decode_sample(self, raw: dict[str, bytes], shard_path: Path, key: str) -> dict[str, Any] | None:
        required = ("latent.pth", "valid_latent_tokens.pth", "text.pth", "valid_text_tokens.pth")
        if any(field not in raw for field in required):
            return None

        latent = _torch_load_bytes(raw["latent.pth"])
        valid_latent = _scalar_int(_torch_load_bytes(raw["valid_latent_tokens.pth"]), default=0)
        audio = _feature_time_major(latent, feature_dim=self.feature_dim)
        audio_len = max(1, min(valid_latent, int(audio.shape[0])))
        if self.max_audio_frames is not None:
            audio_len = min(audio_len, self.max_audio_frames)
        if audio_len < self.min_audio_frames:
            return None
        audio = audio[:audio_len].contiguous()
        if self.normalize_audio:
            audio = _normalize_feature(audio, self.mean_scale, self.std_scale)

        text = _to_tensor(_torch_load_bytes(raw["text.pth"])).float()
        if text.ndim == 3 and text.shape[0] == 1:
            text = text.squeeze(0)
        if text.ndim != 2:
            raise ValueError(f"Expected text embedding [T,D], got {tuple(text.shape)} from {shard_path}:{key}")
        if self.text_dim is not None and int(text.shape[-1]) != self.text_dim:
            raise ValueError(
                f"Expected text embedding dim {self.text_dim}, got {int(text.shape[-1])} from {shard_path}:{key}"
            )
        text_len = _scalar_int(_torch_load_bytes(raw["valid_text_tokens.pth"]), default=int(text.shape[0]))
        text_len = max(1, min(text_len, int(text.shape[0])))
        text = text[:text_len].contiguous()

        meta: dict[str, Any] = {}
        if "json" in raw:
            try:
                meta = json.loads(raw["json"].decode("utf-8"))
            except Exception:
                meta = {}

        return {
            "audio": audio,
            "audio_lengths": torch.tensor(int(audio.shape[0]), dtype=torch.long),
            "text": text,
            "text_lengths": torch.tensor(text_len, dtype=torch.long),
            "prompt": meta.get("prompt", ""),
            "audio_path": meta.get("audio_path", ""),
        }

    def _iter_shard(self, shard_path: Path):
        current_key: str | None = None
        current: dict[str, bytes] = {}
        try:
            with tarfile.open(shard_path, "r:*") as tar:
                for member in tar:
                    if not member.isfile():
                        continue
                    parsed = _split_wds_member_name(member.name)
                    if parsed is None:
                        continue
                    key, field = parsed
                    if field not in {"json", "latent.pth", "valid_latent_tokens.pth", "text.pth", "valid_text_tokens.pth"}:
                        continue
                    if current_key is not None and key != current_key:
                        sample = self._decode_sample(current, shard_path, current_key)
                        if sample is not None:
                            yield sample
                        current = {}
                    current_key = key
                    extracted = tar.extractfile(member)
                    if extracted is not None:
                        current[field] = extracted.read()

                if current_key is not None:
                    sample = self._decode_sample(current, shard_path, current_key)
                    if sample is not None:
                        yield sample
        except Exception:
            if not self.skip_errors:
                raise

    def __iter__(self):
        rank, world_size = _distributed_rank_world()
        worker = get_worker_info()
        worker_id = int(worker.id) if worker is not None else 0
        num_workers = int(worker.num_workers) if worker is not None else 1
        global_workers = max(1, world_size * num_workers)
        global_worker_id = rank * num_workers + worker_id
        process_limit = self._process_sample_limit(world_size)
        worker_limit = process_limit // num_workers + (1 if worker_id < process_limit % num_workers else 0)
        yielded = 0
        cycle_idx = 0

        while yielded < worker_limit:
            made_progress = False
            repeat_idx = cycle_idx % self.repeat
            for shard_idx, shard_path in enumerate(self._ordered_shards(repeat_idx + cycle_idx // self.repeat)):
                if shard_idx % global_workers != global_worker_id:
                    continue
                for sample in self._iter_shard(shard_path):
                    yield sample
                    yielded += 1
                    made_progress = True
                    if yielded >= worker_limit:
                        return
                    if self.max_samples is not None and yielded >= self.max_samples:
                        return
            if not made_progress:
                return
            cycle_idx += 1


# Dynamic Batch Sampler
class DynamicBatchSampler(Sampler[list[int]]):
    """Extension of Sampler that will do the following:
    1.  Change the batch size (essentially number of sequences)
        in a batch to ensure that the total number of frames are less
        than a certain threshold.
    2.  Make sure the padding efficiency in the batch is high.
    3.  Shuffle batches each epoch while maintaining reproducibility.
    """

    def __init__(
        self, sampler: Sampler[int], frames_threshold: int, max_samples=0, random_seed=None, drop_residual: bool = False
    ):
        self.sampler = sampler
        self.frames_threshold = frames_threshold
        self.max_samples = max_samples
        self.batch_size = None
        self.random_seed = random_seed
        self.epoch = 0

        indices, batches = [], []
        data_source = getattr(self.sampler, "data_source", None)
        if data_source is None:
            data_source = getattr(self.sampler, "dataset", None)
        if data_source is None:
            raise AttributeError("sampler must expose either `data_source` or `dataset`.")

        for idx in tqdm(
            self.sampler,
            desc="Sorting with sampler... if slow, check whether dataset is provided with duration",
            disable=not _show_progress(),
        ):
            indices.append((idx, data_source.get_frame_len(idx)))
        indices.sort(key=lambda elem: elem[1])

        batch = []
        batch_frames = 0
        for idx, frame_len in tqdm(
            indices,
            desc=f"Creating dynamic batches with {frames_threshold} audio frames per gpu",
            disable=not _show_progress(),
        ):
            if batch_frames + frame_len <= self.frames_threshold and (max_samples == 0 or len(batch) < max_samples):
                batch.append(idx)
                batch_frames += frame_len
            else:
                if len(batch) > 0:
                    batches.append(batch)
                if frame_len <= self.frames_threshold:
                    batch = [idx]
                    batch_frames = frame_len
                else:
                    batch = []
                    batch_frames = 0

        if not drop_residual and len(batch) > 0:
            batches.append(batch)

        del indices
        self.batches = batches

        # Dynamic batches intentionally have variable sample counts, so exposing a fake fixed
        # batch_size makes Accelerate's BatchSamplerShard drop most non-max-size batches.
        self.drop_last = False

    def set_epoch(self, epoch: int) -> None:
        """Sets the epoch for this sampler."""
        self.epoch = epoch
        if hasattr(self.sampler, "set_epoch"):
            self.sampler.set_epoch(epoch)

    def __iter__(self):
        # Use both random_seed and epoch for deterministic but different shuffling per epoch
        if self.random_seed is not None:
            g = torch.Generator()
            g.manual_seed(self.random_seed + self.epoch)
            # Use PyTorch's random permutation for better reproducibility across PyTorch versions
            indices = torch.randperm(len(self.batches), generator=g).tolist()
            batches = [self.batches[i] for i in indices]
        else:
            batches = self.batches
        return iter(batches)

    def __len__(self):
        return len(self.batches)

def _scalar_long(value: Any, default: int) -> int:
    if value is None:
        return int(default)
    if torch.is_tensor(value):
        return int(value.reshape(-1)[0].item())
    return int(value)


def _collate_text(batch: list[dict[str, Any]]) -> tuple[Any, torch.Tensor]:
    text_items = [item["text"] for item in batch]
    length_items = [item.get("text_lengths") for item in batch]

    if all(torch.is_tensor(text) for text in text_items):
        tensors = [text.detach().clone() for text in text_items]
        lengths = torch.LongTensor(
            [
                _scalar_long(length, tensor.shape[0] if tensor.ndim > 0 else 1)
                for length, tensor in zip(length_items, tensors, strict=True)
            ]
        )
        max_len = int(lengths.amax().item()) if len(lengths) else 0
        if tensors[0].ndim == 1:
            padded = [F.pad(tensor[:length], (0, max_len - int(length)), value=-1) for tensor, length in zip(tensors, lengths, strict=True)]
            return torch.stack(padded), lengths
        if tensors[0].ndim == 2:
            padded = [
                F.pad(tensor[:length], (0, 0, 0, max_len - int(length)), value=0.0)
                for tensor, length in zip(tensors, lengths, strict=True)
            ]
            return torch.stack(padded), lengths
        raise ValueError(f"Unsupported tensor text rank: {tensors[0].ndim}")

    texts = [str(text) for text in text_items]
    lengths = torch.LongTensor([_scalar_long(length, len(text)) for length, text in zip(length_items, texts, strict=True)])
    return texts, lengths


def collate_fn(batch):
    audio_items = []
    for item in batch:
        audio = _to_tensor(item["audio"]).float()
        if audio.ndim == 3 and audio.shape[0] == 1:
            audio = audio.squeeze(0)
        if audio.ndim not in {1, 2}:
            raise ValueError(f"Expected collated audio item [N] or [T,C], got {tuple(audio.shape)}")
        audio_items.append(audio.contiguous())
    audio_lengths = torch.LongTensor(
        [_scalar_long(item.get("audio_lengths"), audio.shape[0]) for item, audio in zip(batch, audio_items, strict=True)]
    )
    max_audio_length = int(audio_lengths.amax().item())

    padded_audio = []
    if audio_items[0].ndim == 1:
        for audio, length in zip(audio_items, audio_lengths, strict=True):
            audio = audio[: int(length)]
            padded_audio.append(F.pad(audio, (0, max_audio_length - audio.shape[0]), value=0.0))
    else:
        for audio, length in zip(audio_items, audio_lengths, strict=True):
            audio = audio[: int(length)]
            padded_audio.append(F.pad(audio, (0, 0, 0, max_audio_length - audio.shape[0]), value=0.0))
    audio = torch.stack(padded_audio)

    text, text_lengths = _collate_text(batch)

    out = dict(
        audio=audio,
        audio_lengths=audio_lengths,
        text=text,
        text_lengths=text_lengths,
    )
    for key in ("prompt", "audio_path"):
        if any(key in item for item in batch):
            out[key] = [item.get(key, "") for item in batch]
    return out
