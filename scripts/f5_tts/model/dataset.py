from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset, Sampler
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
