from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer, UMT5Config, UMT5EncoderModel

from scripts.f5_tts.model.utils import convert_char_to_pinyin, list_str_to_idx, list_str_to_tensor
from scripts.f5_tts.representations.base import TextEncoderOutput


def _parse_dtype(dtype: str | torch.dtype | None) -> torch.dtype | None:
    if dtype is None or isinstance(dtype, torch.dtype):
        return dtype
    value = str(dtype).lower().replace("torch.", "")
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "half": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if value not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype}")
    return mapping[value]


def _resolve_hf_cache_path(path: str | Path) -> Path:
    """Resolve either a normal HF dir or a models--org--repo cache root."""
    root = Path(path).expanduser()
    if (root / "config.json").is_file():
        return root

    snapshots_dir = root / "snapshots"
    if snapshots_dir.is_dir():
        ref_path = root / "refs" / "main"
        if ref_path.is_file():
            snapshot = snapshots_dir / ref_path.read_text(encoding="utf-8").strip()
            if snapshot.is_dir():
                return snapshot
        snapshots = sorted(p for p in snapshots_dir.iterdir() if p.is_dir())
        if snapshots:
            return snapshots[-1]

    return root


def _has_weight_file(path: Path) -> bool:
    names = (
        "pytorch_model.bin",
        "model.safetensors",
        "tf_model.h5",
        "flax_model.msgpack",
    )
    return (
        any((path / name).is_file() for name in names)
        or any(path.glob("model-*.safetensors"))
        or any(path.glob("model.safetensors-*.safetensors"))
        or any(path.glob("pytorch_model-*.bin"))
    )


def _infer_hidden_size(config: Any, *, label: str, path: Path) -> int:
    hidden_size = getattr(config, "hidden_size", None)
    if hidden_size is None and getattr(config, "text_config", None) is not None:
        hidden_size = getattr(config.text_config, "hidden_size", None)
    if hidden_size is None:
        raise ValueError(f"Could not infer {label} hidden_size from config at {path}")
    return int(hidden_size)


def _load_vocab(vocab_path: str | Path) -> tuple[dict[str, int], int]:
    path = Path(vocab_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Text vocab file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        vocab_char_map = {char.rstrip("\n"): i for i, char in enumerate(f)}
    if vocab_char_map.get(" ") != 0:
        raise ValueError(f"Text vocab must contain space as index 0: {path}")
    return vocab_char_map, len(vocab_char_map)


class CharTextEncoder:
    """F5-style byte/char/pinyin tokenizer adapter.

    It returns integer ids [B, T] with -1 padding, matching the original F5-TTS
    text path. Despite the class name, tokenizer="byte" is also supported.
    """

    name = "char"
    is_embedding = False
    output_dim = None

    def __init__(
        self,
        tokenizer: str = "char",
        vocab_path: str | None = None,
        tokenizer_path: str | None = None,
        convert_pinyin: bool | None = None,
        polyphone: bool = True,
        **_: Any,
    ) -> None:
        self.tokenizer = tokenizer
        self.vocab_path = tokenizer_path if tokenizer == "custom" and tokenizer_path else vocab_path
        self.polyphone = bool(polyphone)
        self.convert_pinyin = tokenizer == "pinyin" if convert_pinyin is None else bool(convert_pinyin)
        if tokenizer == "byte":
            self.vocab_char_map = None
            self.num_embeddings = 256
        else:
            if self.vocab_path is None:
                raise ValueError("vocab_path is required for char/pinyin/custom text encoders.")
            self.vocab_char_map, self.num_embeddings = _load_vocab(self.vocab_path)

    def _normalize(self, texts: list[str]) -> list[str] | list[list[str]]:
        if self.convert_pinyin:
            return convert_char_to_pinyin(texts, polyphone=self.polyphone)
        return texts

    def encode(self, texts: list[str], *, device: torch.device | str | None = None) -> TextEncoderOutput:
        norm_texts = self._normalize(texts)
        if self.vocab_char_map is None:
            tokens = list_str_to_tensor(norm_texts)  # type: ignore[arg-type]
        else:
            tokens = list_str_to_idx(norm_texts, self.vocab_char_map)
        lengths = (tokens != -1).sum(dim=1).long()
        if device is not None:
            tokens = tokens.to(device)
            lengths = lengths.to(device)
        return TextEncoderOutput(tokens=tokens, lengths=lengths, is_embedding=False)


class UMT5TextEncoder:
    """Frozen UMT5 encoder loaded directly from a local HuggingFace path/cache."""

    name = "umt5"
    is_embedding = True

    def __init__(
        self,
        model_dir: str = "/inspire/qb-ilm2/project/embodied-multimodality/public/zhaoguojie/MOVA-audio/ckpt/models--google--umt5-base",
        model_name: str = "google/umt5-base",
        tokenizer_dir: str | None = None,
        cache_dir: str | None = None,
        max_length: int = 512,
        dtype: str | torch.dtype | None = "float16",
        local_files_only: bool = True,
        output_dim: int | None = None,
        freeze: bool = True,
        normalize: bool = False,
        add_input_embeddings: bool = False,
        fix_mistral_regex: bool = True,
        **_: Any,
    ) -> None:
        self.model_name = str(model_name)
        self.model_dir = str(model_dir)
        self.tokenizer_dir = str(tokenizer_dir) if tokenizer_dir is not None else self.model_dir
        self.cache_dir = cache_dir
        self.max_length = int(max_length)
        self.dtype = _parse_dtype(dtype)
        self.local_files_only = bool(local_files_only)
        self.freeze = bool(freeze)
        self.normalize = bool(normalize)
        self.add_input_embeddings = bool(add_input_embeddings)
        self.fix_mistral_regex = bool(fix_mistral_regex)
        self._model_path = _resolve_hf_cache_path(self.model_dir)
        self._tokenizer_path = _resolve_hf_cache_path(self.tokenizer_dir)
        self._config = UMT5Config.from_pretrained(str(self._model_path), local_files_only=self.local_files_only)
        config_dim = int(self._config.d_model)
        if output_dim is not None and int(output_dim) != config_dim:
            raise ValueError(
                f"UMT5 output_dim={output_dim} does not match config d_model={config_dim} at {self._model_path}"
            )
        self.output_dim = config_dim
        self._model = None
        self._tokenizer = None
        self._device: torch.device | None = None

    def _ensure_loaded(self, device: torch.device):
        if self._model is not None and self._tokenizer is not None:
            if self._device != device:
                self._model = self._model.to(device)
                self._device = device
            return self._model, self._tokenizer

        if not _has_weight_file(self._model_path):
            raise FileNotFoundError(
                f"UMT5 model weights for {self.model_name} were not found in "
                f"{self._model_path}. Expected pytorch_model.bin, model.safetensors, or sharded weight files. "
                "The cache root you provided currently appears to contain config/tokenizer files only."
            )

        model_kwargs: dict[str, Any] = {
            "config": self._config,
            "cache_dir": self.cache_dir,
            "local_files_only": self.local_files_only,
        }
        if self.dtype is not None:
            model_kwargs["torch_dtype"] = self.dtype
        self._model = UMT5EncoderModel.from_pretrained(str(self._model_path), **model_kwargs).to(device).eval()
        if self.freeze:
            self._model.requires_grad_(False)
        self._tokenizer = AutoTokenizer.from_pretrained(
            str(self._tokenizer_path),
            cache_dir=self.cache_dir,
            local_files_only=self.local_files_only,
            fix_mistral_regex=self.fix_mistral_regex,
        )
        self.output_dim = int(self._model.config.d_model)
        self._device = device
        return self._model, self._tokenizer

    @torch.no_grad()
    def encode(self, texts: list[str], *, device: torch.device | str | None = None) -> TextEncoderOutput:
        device = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, tokenizer = self._ensure_loaded(device)
        inputs = tokenizer(
            texts,
            padding="longest",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        input_ids = inputs.input_ids.to(device)
        attention_mask = inputs.attention_mask.to(device)
        output = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=self.add_input_embeddings)
        embeddings = output.last_hidden_state
        if self.normalize:
            embeddings = F.layer_norm(embeddings, (model.config.d_model,), eps=1e-6)
        if self.add_input_embeddings:
            first_hidden = output.hidden_states[0]
            if self.normalize:
                first_hidden = F.layer_norm(first_hidden, (model.config.d_model,), eps=1e-6)
            embeddings = embeddings + first_hidden
        lengths = attention_mask.sum(dim=1).long()
        return TextEncoderOutput(tokens=embeddings.to(device=device, dtype=torch.float32), lengths=lengths, is_embedding=True)


class Qwen35TextEncoder:
    """Frozen Qwen3.5 text hidden-state encoder loaded from local ckpts."""

    name = "qwen3.5"
    is_embedding = True

    def __init__(
        self,
        model_dir: str = "/inspire/qb-ilm2/project/embodied-multimodality/public/zhaoguojie/flowmatching_tts_exp/ckpts/models--Qwen--Qwen3.5-4B",
        tokenizer_dir: str | None = None,
        cache_dir: str | None = None,
        max_length: int = 512,
        dtype: str | torch.dtype | None = "float16",
        local_files_only: bool = True,
        output_dim: int | None = None,
        freeze: bool = True,
        normalize: bool = False,
        add_input_embeddings: bool = False,
        trust_remote_code: bool = False,
        attn_implementation: str | None = None,
        **_: Any,
    ) -> None:
        self.model_dir = str(model_dir)
        self.tokenizer_dir = str(tokenizer_dir) if tokenizer_dir is not None else self.model_dir
        self.cache_dir = cache_dir
        self.max_length = int(max_length)
        self.dtype = _parse_dtype(dtype)
        self.local_files_only = bool(local_files_only)
        self.freeze = bool(freeze)
        self.normalize = bool(normalize)
        self.add_input_embeddings = bool(add_input_embeddings)
        self.trust_remote_code = bool(trust_remote_code)
        self.attn_implementation = attn_implementation
        self._model_path = _resolve_hf_cache_path(self.model_dir)
        self._tokenizer_path = _resolve_hf_cache_path(self.tokenizer_dir)
        self._config = AutoConfig.from_pretrained(
            str(self._model_path),
            local_files_only=self.local_files_only,
            trust_remote_code=self.trust_remote_code,
        )
        self._hidden_size = _infer_hidden_size(self._config, label="Qwen3.5", path=self._model_path)
        self.output_dim = int(output_dim or self._hidden_size)
        self._model = None
        self._tokenizer = None
        self._device: torch.device | None = None

    def _ensure_loaded(self, device: torch.device):
        if self._model is not None and self._tokenizer is not None:
            if self._device != device:
                self._model = self._model.to(device)
                self._device = device
            return self._model, self._tokenizer

        if not _has_weight_file(self._model_path):
            raise FileNotFoundError(
                "Qwen3.5 model weights were not found in "
                f"{self._model_path}. Expected model.safetensors or sharded weight files. "
                "Download the checkpoint into ckpts first, for example with HF_ENDPOINT=https://hf-mirror.com."
            )

        model_kwargs: dict[str, Any] = {
            "config": self._config,
            "cache_dir": self.cache_dir,
            "local_files_only": self.local_files_only,
            "trust_remote_code": self.trust_remote_code,
        }
        if self.dtype is not None:
            model_kwargs["torch_dtype"] = self.dtype
        if self.attn_implementation is not None:
            model_kwargs["attn_implementation"] = self.attn_implementation
        self._model = AutoModel.from_pretrained(str(self._model_path), **model_kwargs).to(device).eval()
        if self.freeze:
            self._model.requires_grad_(False)
        self._tokenizer = AutoTokenizer.from_pretrained(
            str(self._tokenizer_path),
            cache_dir=self.cache_dir,
            local_files_only=self.local_files_only,
            trust_remote_code=self.trust_remote_code,
        )
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token or self._tokenizer.unk_token
        if self._tokenizer.pad_token_id is not None and getattr(self._model.config, "pad_token_id", None) is None:
            self._model.config.pad_token_id = self._tokenizer.pad_token_id
        self._hidden_size = _infer_hidden_size(self._model.config, label="Qwen3.5", path=self._model_path)
        self.output_dim = self._hidden_size
        self._device = device
        return self._model, self._tokenizer

    @torch.no_grad()
    def encode(self, texts: list[str], *, device: torch.device | str | None = None) -> TextEncoderOutput:
        device = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, tokenizer = self._ensure_loaded(device)
        inputs = tokenizer(
            texts,
            padding="longest",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        input_ids = inputs.input_ids.to(device)
        attention_mask = inputs.attention_mask.to(device)
        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=self.add_input_embeddings,
            use_cache=False,
        )
        embeddings = output.last_hidden_state
        if self.normalize:
            embeddings = F.layer_norm(embeddings, (self._hidden_size,), eps=1e-6)
        if self.add_input_embeddings:
            first_hidden = output.hidden_states[0]
            if self.normalize:
                first_hidden = F.layer_norm(first_hidden, (self._hidden_size,), eps=1e-6)
            embeddings = embeddings + first_hidden
        lengths = attention_mask.sum(dim=1).long()
        return TextEncoderOutput(tokens=embeddings.to(device=device, dtype=torch.float32), lengths=lengths, is_embedding=True)
