"""Evaluate MOSS tokenizer-flow reconstruction checkpoints.

The script expects a project logs directory, finds the latest run/checkpoint,
samples paired clean/coarse rows from a JSONL manifest, writes audio examples,
and compares tokenizer reconstruction vs. flow reconstruction against clean
audio.

SIGMOS is intentionally omitted by default because it is speech-quality
specific. FAD is optional: when ``--fad_backend encodec`` or
``--fad_backend clap`` is enabled, this script reports an embedding Frechet
distance as ``fad_x100``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
from omegaconf import OmegaConf
from scipy.linalg import sqrtm
from tqdm.auto import tqdm

if __package__ in {None, ""}:
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

from scripts.moss_audio_tokenizer_flow.audio import load_audio, save_audio


DEFAULT_RUNS_ROOT = Path(
    "/inspire/qb-ilm2/project/embodied-multimodality/public/zhaoguojie/"
    "flowmatching_tts_exp/logs/moss_audio_tokenizer_flow"
)
DEFAULT_MANIFEST = Path(
    "/inspire/qb-ilm2/project/embodied-multimodality/public/zhaoguojie/"
    "flowmatching_tts_exp/data/pairs.jsonl"
)


def _checkpoint_step(path: Path) -> int:
    if path.name == "last.pt":
        return 10**18
    match = re.match(r"update_(\d+)\.pt$", path.name)
    if match:
        return int(match.group(1))
    return -1


def _find_latest_run(runs_root: Path) -> Path:
    runs_root = runs_root.expanduser().resolve()
    if (runs_root / "train_config.yaml").is_file() and (runs_root / "checkpoints").is_dir():
        return runs_root

    candidates = []
    for cfg in runs_root.rglob("train_config.yaml"):
        run_dir = cfg.parent
        if (run_dir / "checkpoints").is_dir():
            candidates.append(run_dir)
    if not candidates:
        raise FileNotFoundError(f"No run with train_config.yaml + checkpoints under {runs_root}")
    return max(candidates, key=lambda p: (p.stat().st_mtime, p.as_posix()))


def _find_latest_checkpoint(run_dir: Path) -> Path:
    ckpt_dir = run_dir / "checkpoints"
    candidates = [p for p in ckpt_dir.glob("*.pt") if p.is_file()]
    if not candidates:
        raise FileNotFoundError(f"No .pt checkpoint under {ckpt_dir}")
    return max(candidates, key=lambda p: (_checkpoint_step(p), p.stat().st_mtime))


def _read_manifest(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line_no, raw in enumerate(f, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError:
                print(f"[manifest] skip malformed line {line_no}: {path}", flush=True)
                continue
            if "clean_path" in row and "coarse_path" in row:
                rows.append(row)
    if not rows:
        raise RuntimeError(f"No valid rows in manifest: {path}")
    return rows


def _slug(value: Any, max_len: int = 96) -> str:
    text = str(value) if value is not None else "item"
    text = text.replace("/", "_").replace("\\", "_")
    text = re.sub(r"[\s]+", " ", text).strip()
    text = re.sub(r"[^0-9A-Za-z._ \-\u4e00-\u9fff]+", "_", text)
    return (text[:max_len].strip(" ._") or "item")


def _save_mp3(path: Path, wav: torch.Tensor, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_audio(str(path), wav.detach().cpu().float().clamp(-1.0, 1.0), sample_rate)


def _load_pair(row: dict[str, Any], sample_rate: int, channels: int) -> tuple[torch.Tensor, torch.Tensor]:
    clean = load_audio(str(row["clean_path"]), sample_rate, channels)
    coarse = load_audio(str(row["coarse_path"]), sample_rate, channels)
    n = min(clean.shape[-1], coarse.shape[-1])
    if n <= 0:
        raise RuntimeError(f"empty pair: {row.get('id', row.get('clean_path'))}")
    return clean[..., :n], coarse[..., :n]


def _crop_pair(
    clean: torch.Tensor,
    coarse: torch.Tensor,
    length: int,
    rng: random.Random,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    n = min(clean.shape[-1], coarse.shape[-1])
    clean, coarse = clean[..., :n], coarse[..., :n]
    if n >= length:
        start = rng.randint(0, n - length)
        return clean[..., start : start + length], coarse[..., start : start + length], start
    pad = length - n
    return F.pad(clean, (0, pad)), F.pad(coarse, (0, pad)), 0


@torch.inference_mode()
def _enhance(model, coarse: torch.Tensor, device: str, steps: int, progress: bool = False) -> torch.Tensor:
    coarse_b = coarse.unsqueeze(0).to(device=device, dtype=torch.float32)
    return model.enhance(coarse_b, steps=steps, progress=progress).squeeze(0).detach().cpu().float()


@torch.inference_mode()
def _enhance_batch(model, coarse: torch.Tensor, device: str, steps: int) -> torch.Tensor:
    """Enhance a fixed-length batch ``[B, C, T]`` and return CPU float audio."""
    coarse_b = coarse.to(device=device, dtype=torch.float32, non_blocking=True)
    return model.enhance(coarse_b, steps=steps, progress=False).detach().cpu().float()


@torch.inference_mode()
def _enhance_feature_with_progress(
    model,
    conditioning_spectrogram: torch.Tensor,
    steps: int,
    pbar: tqdm | None,
) -> torch.Tensor:
    """Same ODE as ``model.enhance_feature`` but lets eval own one outer progress bar."""
    conditioning_for_model = conditioning_spectrogram
    if model.condition_noise_scale > 0.0:
        conditioning_for_model = conditioning_for_model + model.condition_noise_scale * torch.randn_like(
            conditioning_for_model
        )
    if model.flow_start == "noise":
        interp_state_spec = model.flow_noise_scale * torch.randn_like(conditioning_spectrogram)
    elif model.flow_start == "coarse_noise":
        interp_state_spec = conditioning_spectrogram + model.flow_noise_scale * torch.randn_like(
            conditioning_spectrogram
        )
    else:
        interp_state_spec = conditioning_spectrogram.clone()

    delta_flow_time = 1.0 / float(steps)
    for step_index in range(steps):
        mid_flow_time = torch.full(
            (conditioning_for_model.shape[0],),
            (step_index + 0.5) / steps,
            device=conditioning_for_model.device,
            dtype=conditioning_for_model.dtype,
        )
        velocity = model.predict_velocity(interp_state_spec, conditioning_for_model, mid_flow_time)
        interp_state_spec = interp_state_spec + delta_flow_time * velocity
        if pbar is not None:
            pbar.update(1)
    return interp_state_spec


@torch.inference_mode()
def _enhance_full_item(
    model,
    coarse: torch.Tensor,
    device: str,
    steps: int,
    segment_batch_size: int,
    desc: str,
) -> torch.Tensor:
    """Enhance one full waveform by batching its fixed-length segments."""
    coarse_b = coarse.unsqueeze(0).to(device=device, dtype=torch.float32)
    total_samples = coarse_b.shape[-1]
    seg_len = int(model.segment_length_samples)
    chunks: list[torch.Tensor] = []
    for seg_start in range(0, total_samples, seg_len):
        chunk = coarse_b[..., seg_start : seg_start + seg_len]
        if chunk.shape[-1] < seg_len:
            chunk = F.pad(chunk, (0, seg_len - chunk.shape[-1]))
        chunks.append(chunk)

    if not chunks:
        return coarse.detach().cpu().float()

    bs = max(int(segment_batch_size), 1)
    n_batches = math.ceil(len(chunks) / bs)
    enhanced_specs: list[torch.Tensor] = []
    with tqdm(total=n_batches * steps, desc=desc, leave=False) as step_bar:
        for i in range(0, len(chunks), bs):
            waveform_batch = torch.cat(chunks[i : i + bs], dim=0)
            conditioning_spec = model._normalize_feature(model.waveform_to_feature(waveform_batch))
            enhanced_spec = _enhance_feature_with_progress(model, conditioning_spec, steps, step_bar)
            enhanced_specs.append(model._denormalize_feature(enhanced_spec))

    spec_segments = torch.cat(enhanced_specs, dim=0)
    concatenated_spec = spec_segments.permute(1, 2, 0, 3).reshape(
        1,
        spec_segments.shape[1],
        spec_segments.shape[2],
        spec_segments.shape[0] * spec_segments.shape[3],
    )
    total_padded_samples = len(chunks) * seg_len
    enhanced_waveform = model.feature_to_waveform(concatenated_spec, total_padded_samples)
    return enhanced_waveform[..., :total_samples].squeeze(0).detach().cpu().float()


def _align_pair(est: torch.Tensor, ref: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if est.ndim == 1:
        est = est.unsqueeze(0)
    if ref.ndim == 1:
        ref = ref.unsqueeze(0)
    channels = min(est.shape[0], ref.shape[0])
    n = min(est.shape[-1], ref.shape[-1])
    return est[:channels, :n].float(), ref[:channels, :n].float()


def si_sdr(est: torch.Tensor, ref: torch.Tensor, eps: float = 1e-8) -> float:
    est, ref = _align_pair(est, ref)
    est = est - est.mean(dim=-1, keepdim=True)
    ref = ref - ref.mean(dim=-1, keepdim=True)
    dot = torch.sum(est * ref, dim=-1, keepdim=True)
    target = dot * ref / (torch.sum(ref * ref, dim=-1, keepdim=True) + eps)
    noise = est - target
    val = 10.0 * torch.log10((torch.sum(target * target, dim=-1) + eps) / (torch.sum(noise * noise, dim=-1) + eps))
    return float(val.mean().item())


def logspec_mse(est: torch.Tensor, ref: torch.Tensor, sample_rate: int, eps: float = 1e-8) -> float:
    est, ref = _align_pair(est, ref)
    n_fft = max(int(round(0.032 * sample_rate)), 16)
    hop = max(int(round(0.008 * sample_rate)), 1)
    window = torch.hann_window(n_fft)

    def spec(x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(-1, x.shape[-1])
        out = torch.stft(
            flat,
            n_fft=n_fft,
            win_length=n_fft,
            hop_length=hop,
            window=window,
            center=True,
            return_complex=True,
        )
        return out.abs().pow(2)

    a = 10.0 * torch.log10(spec(est).clamp_min(eps))
    b = 10.0 * torch.log10(spec(ref).clamp_min(eps))
    return float(torch.mean((a - b).abs().pow(2)).item())


def fwssnr(est: torch.Tensor, ref: torch.Tensor, sample_rate: int, eps: float = 1e-8) -> float:
    """Frequency-weighted segmental SNR approximation.

    FlowDec uses pysepm's fwSNRseg; pysepm is not installed in this environment.
    This implementation follows the same spirit: frame-wise SNR weighted by the
    reference spectrum energy, then clipped and averaged.
    """
    est, ref = _align_pair(est, ref)
    n_fft = max(int(round(0.030 * sample_rate)), 32)
    hop = max(int(round(n_fft * 0.25)), 1)
    window = torch.hann_window(n_fft)
    vals = []
    for ch in range(ref.shape[0]):
        r = torch.stft(ref[ch], n_fft=n_fft, hop_length=hop, win_length=n_fft, window=window, return_complex=True)
        e = torch.stft(est[ch], n_fft=n_fft, hop_length=hop, win_length=n_fft, window=window, return_complex=True)
        r_pow = r.abs().pow(2)
        noise_pow = (r - e).abs().pow(2)
        weights = r_pow / (r_pow.sum(dim=0, keepdim=True) + eps)
        frame_snr = (weights * (10.0 * torch.log10((r_pow + eps) / (noise_pow + eps)))).sum(dim=0)
        vals.append(frame_snr.clamp(-10.0, 35.0).mean())
    return float(torch.stack(vals).mean().item())


def _metric_row(kind: str, item_index: int, row: dict[str, Any], est: torch.Tensor, ref: torch.Tensor, sr: int) -> dict[str, Any]:
    return {
        "item_index": item_index,
        "id": row.get("id", ""),
        "kind": kind,
        "si_sdr": si_sdr(est, ref),
        "fwssnr": fwssnr(est, ref, sr),
        "logspec_mse": logspec_mse(est, ref, sr),
    }


class EncodecFAD:
    def __init__(self, device: str) -> None:
        from encodec import EncodecModel

        self.device = device
        self.model = EncodecModel.encodec_model_48khz(pretrained=True).eval().to(device)

    @torch.inference_mode()
    def embed(self, wav: torch.Tensor, sample_rate: int) -> np.ndarray:
        return self.embed_batch(wav.unsqueeze(0), sample_rate)[0]

    @torch.inference_mode()
    def embed_batch(self, wav: torch.Tensor, sample_rate: int) -> np.ndarray:
        wav = wav.detach().cpu().float()
        if wav.ndim == 2:
            wav = wav.unsqueeze(0)
        if sample_rate != 48000:
            wav = torchaudio.functional.resample(wav, sample_rate, 48000)
        if wav.shape[1] == 1:
            wav = wav.repeat(1, 2, 1)
        elif wav.shape[1] > 2:
            wav = wav[:, :2]
        elif wav.shape[1] < 2:
            wav = F.pad(wav, (0, 0, 0, 2 - wav.shape[1]))
        feat = self.model.encoder(wav.to(self.device))
        feat = feat.float().mean(dim=-1)
        return feat.detach().cpu().numpy()


class ClapFAD:
    def __init__(self, device: str, checkpoint: str | None = None, amodel: str = "HTSAT-base") -> None:
        import laion_clap

        self.device = device
        self.model = laion_clap.CLAP_Module(enable_fusion=False, amodel=amodel, device=device)
        if checkpoint:
            self.model.load_ckpt(ckpt=checkpoint)
        else:
            self.model.load_ckpt()
        self.model.eval()

    @torch.inference_mode()
    def embed(self, wav: torch.Tensor, sample_rate: int) -> np.ndarray:
        return self.embed_batch(wav.unsqueeze(0), sample_rate)[0]

    @torch.inference_mode()
    def embed_batch(self, wav: torch.Tensor, sample_rate: int) -> np.ndarray:
        wav = wav.detach().cpu().float()
        if wav.ndim == 2:
            wav = wav.unsqueeze(0)
        if wav.shape[1] > 1:
            wav = wav.mean(dim=1)
        else:
            wav = wav[:, 0]
        if sample_rate != 48000:
            wav = torchaudio.functional.resample(wav, sample_rate, 48000)
        audio = wav.clamp(-1.0, 1.0).numpy().astype(np.float32)

        # laion_clap versions differ slightly: some prefer a stacked ndarray,
        # some accept a Python list. Try both without hard-failing the eval.
        try:
            emb = self.model.get_audio_embedding_from_data(x=audio, use_tensor=False)
        except Exception:
            emb = self.model.get_audio_embedding_from_data(x=[audio[i] for i in range(audio.shape[0])], use_tensor=False)
        if torch.is_tensor(emb):
            emb = emb.detach().cpu().numpy()
        emb = np.asarray(emb)
        return emb.reshape(emb.shape[0], -1)


def _init_clap_fad_with_fallback(
    device: str,
    checkpoint: str | None,
    amodel: str,
) -> tuple[ClapFAD | None, str | None, str | None]:
    tried: list[str] = []
    candidates = [amodel] if amodel else []
    for candidate in ("HTSAT-tiny", "HTSAT-base", "HTSAT-large"):
        if candidate not in candidates:
            candidates.append(candidate)

    last_error: str | None = None
    for candidate in candidates:
        tried.append(candidate)
        try:
            return ClapFAD(device=device, checkpoint=checkpoint, amodel=candidate), candidate, None
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
    tried_text = ", ".join(tried)
    return None, None, f"failed for models [{tried_text}]; last error: {last_error}"


def frechet_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or len(a) < 2 or len(b) < 2:
        return float("nan")
    mu_a, mu_b = a.mean(axis=0), b.mean(axis=0)
    cov_a, cov_b = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean = sqrtm(cov_a @ cov_b)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    diff = mu_a - mu_b
    return float(diff @ diff + np.trace(cov_a + cov_b - 2.0 * covmean))


def _summary(rows: list[dict[str, Any]], fad: dict[str, float | None]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_kind.setdefault(str(row["kind"]), []).append(row)

    summary_rows = []
    summary_json: dict[str, Any] = {"n_items": len({r["item_index"] for r in rows}), "kinds": {}}
    for kind, items in sorted(by_kind.items()):
        out: dict[str, Any] = {"kind": kind, "n": len(items)}
        for metric in ("si_sdr", "fwssnr", "logspec_mse"):
            vals = np.asarray([float(x[metric]) for x in items], dtype=np.float64)
            out[f"{metric}_mean"] = float(np.nanmean(vals))
            out[f"{metric}_std"] = float(np.nanstd(vals))
        out["fad_x100"] = fad.get(kind)
        summary_rows.append(out)
        summary_json["kinds"][kind] = out
    return summary_rows, summary_json


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _plot_summary(path: Path, summary_rows: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = [
        ("si_sdr_mean", "SI-SDR ↑"),
        ("fwssnr_mean", "fwSSNR ↑"),
        ("logspec_mse_mean", "logSpecMSE ↓"),
    ]
    if any(row.get("fad_x100") is not None and not math.isnan(float(row.get("fad_x100"))) for row in summary_rows):
        metrics.append(("fad_x100", "FAD x100 ↓"))

    kinds = [row["kind"] for row in summary_rows]
    fig, axes = plt.subplots(1, len(metrics), figsize=(5.0 * len(metrics), 4.2))
    if len(metrics) == 1:
        axes = [axes]
    colors = {"coarse": "#6b7280", "flow": "#2563eb"}
    for ax, (metric, title) in zip(axes, metrics):
        vals = [row.get(metric, np.nan) for row in summary_rows]
        ax.bar(kinds, vals, color=[colors.get(k, "#8b5cf6") for k in kinds])
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        for i, val in enumerate(vals):
            if val is None or (isinstance(val, float) and math.isnan(val)):
                label = "nan"
            else:
                label = f"{float(val):.3g}"
            ax.text(i, 0 if label == "nan" else float(val), label, ha="center", va="bottom", fontsize=9)
    fig.suptitle("Tokenizer coarse vs. flow reconstruction against clean")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _save_item_audio(out_dir: Path, clean: torch.Tensor, coarse: torch.Tensor, flow: torch.Tensor, sr: int, meta: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    _save_mp3(out_dir / "clean.mp3", clean, sr)
    _save_mp3(out_dir / "tokenizer_coarse.mp3", coarse, sr)
    _save_mp3(out_dir / "flow.mp3", flow, sr)
    with (out_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
        f.write("\n")


def _process_full_examples(
    rows: list[dict[str, Any]],
    model,
    device: str,
    output_dir: Path,
    count: int,
    steps: int,
    sample_rate: int,
    channels: int,
    rng: random.Random,
    batch_size: int,
) -> None:
    output_root = output_dir / "full_examples"
    rows_shuffled = rows[:]
    rng.shuffle(rows_shuffled)
    done = 0
    with tqdm(total=count, desc="full examples") as pbar:
        for row in rows_shuffled:
            if done >= count:
                break
            try:
                clean, coarse = _load_pair(row, sample_rate, channels)
                n_segments = math.ceil(coarse.shape[-1] / int(model.segment_length_samples))
                pbar.set_postfix(item=f"{done + 1}/{count}", segments=n_segments)
                flow = _enhance_full_item(
                    model,
                    coarse,
                    device=device,
                    steps=steps,
                    segment_batch_size=batch_size,
                    desc=f"full {done + 1}/{count}",
                )
                stem = f"{done:03d}_{_slug(row.get('id', done))}"
                _save_item_audio(
                    output_root / stem,
                    clean,
                    coarse,
                    flow,
                    sample_rate,
                    {
                        "id": row.get("id", ""),
                        "clean_path": row.get("clean_path", ""),
                        "coarse_path": row.get("coarse_path", ""),
                        "mode": "full",
                        "steps": steps,
                        "sample_rate": sample_rate,
                        "num_samples": int(clean.shape[-1]),
                    },
                )
                done += 1
                pbar.update(1)
            except Exception as exc:
                print(f"[full] skip {row.get('id', row.get('clean_path'))}: {type(exc).__name__}: {exc}", flush=True)


def _process_crop_eval(
    rows: list[dict[str, Any]],
    model,
    device: str,
    output_dir: Path,
    count: int,
    steps: int,
    sample_rate: int,
    channels: int,
    crop_length: int,
    rng: random.Random,
    save_audio_files: bool,
    fad_backend: str,
    clap_checkpoint: str | None,
    clap_model: str,
    batch_size: int,
) -> tuple[list[dict[str, Any]], dict[str, float | None], dict[str, Any]]:
    rows_shuffled = rows[:]
    rng.shuffle(rows_shuffled)
    crop_root = output_dir / "crops"
    metric_rows: list[dict[str, Any]] = []
    errors: list[str] = []

    fad_model = None
    resolved_clap_model: str | None = None
    fad_features: dict[str, list[np.ndarray]] = {"clean": [], "coarse": [], "flow": []}
    if fad_backend == "encodec":
        try:
            fad_model = EncodecFAD(device=device)
        except Exception as exc:
            errors.append(f"FAD disabled: failed to initialize EnCodec backend: {type(exc).__name__}: {exc}")
            fad_model = None
    elif fad_backend == "clap":
        fad_model, resolved_clap_model, clap_error = _init_clap_fad_with_fallback(
            device=device,
            checkpoint=clap_checkpoint,
            amodel=clap_model,
        )
        if fad_model is None:
            errors.append(f"FAD disabled: failed to initialize CLAP backend: {clap_error}")
        else:
            print(f"[eval] CLAP backend initialized with amodel={resolved_clap_model}", flush=True)

    done = 0
    batch_size_i = max(int(batch_size), 1)
    with tqdm(total=count, desc="crop eval") as pbar:
        batch_items: list[tuple[dict[str, Any], torch.Tensor, torch.Tensor, int]] = []

        def flush_batch() -> None:
            nonlocal done, batch_items, fad_model
            if not batch_items:
                return
            current_items = batch_items
            batch_items = []
            clean_batch = torch.stack([item[1] for item in current_items], dim=0)
            coarse_batch = torch.stack([item[2] for item in current_items], dim=0)

            try:
                flow_batch = _enhance_batch(model, coarse_batch, device=device, steps=steps)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and len(current_items) > 1:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    errors.append(
                        f"flow batch OOM at batch_size={len(current_items)}; retrying this batch one item at a time"
                    )
                    for item in current_items:
                        batch_items = [item]
                        flush_batch()
                    return
                msg = f"flow batch failed for {len(current_items)} item(s): {type(exc).__name__}: {exc}"
                errors.append(msg)
                print(f"[crop] skip {msg}", flush=True)
                traceback.print_exc(limit=1)
                return
            except Exception as exc:
                msg = f"flow batch failed for {len(current_items)} item(s): {type(exc).__name__}: {exc}"
                errors.append(msg)
                print(f"[crop] skip {msg}", flush=True)
                traceback.print_exc(limit=1)
                return

            clean_embs = coarse_embs = flow_embs = None
            if fad_model is not None:
                try:
                    clean_embs = fad_model.embed_batch(clean_batch, sample_rate)
                    coarse_embs = fad_model.embed_batch(coarse_batch, sample_rate)
                    flow_embs = fad_model.embed_batch(flow_batch, sample_rate)
                except Exception as exc:
                    errors.append(f"FAD disabled during embedding: {type(exc).__name__}: {exc}")
                    fad_model = None

            for i, (row, clean, coarse, start) in enumerate(current_items):
                flow = flow_batch[i]
                item_index = done
                try:
                    metric_rows.append(_metric_row("coarse", item_index, row, coarse, clean, sample_rate))
                    metric_rows.append(_metric_row("flow", item_index, row, flow, clean, sample_rate))

                    if fad_model is not None and clean_embs is not None and coarse_embs is not None and flow_embs is not None:
                        fad_features["clean"].append(clean_embs[i])
                        fad_features["coarse"].append(coarse_embs[i])
                        fad_features["flow"].append(flow_embs[i])

                    if save_audio_files:
                        stem = f"{item_index:04d}_{_slug(row.get('id', item_index))}"
                        _save_item_audio(
                            crop_root / stem,
                            clean,
                            coarse,
                            flow,
                            sample_rate,
                            {
                                "id": row.get("id", ""),
                                "clean_path": row.get("clean_path", ""),
                                "coarse_path": row.get("coarse_path", ""),
                                "mode": "crop",
                                "crop_start": int(start),
                                "crop_length": int(crop_length),
                                "steps": steps,
                                "sample_rate": sample_rate,
                                "batch_size": len(current_items),
                            },
                        )
                    done += 1
                    pbar.update(1)
                except Exception as exc:
                    msg = f"{row.get('id', row.get('clean_path'))}: {type(exc).__name__}: {exc}"
                    errors.append(msg)
                    print(f"[crop] skip {msg}", flush=True)
                    traceback.print_exc(limit=1)

        for row in rows_shuffled:
            if done + len(batch_items) >= count:
                flush_batch()
                if done >= count:
                    break
            try:
                clean_full, coarse_full = _load_pair(row, sample_rate, channels)
                clean, coarse, start = _crop_pair(clean_full, coarse_full, crop_length, rng)
                batch_items.append((row, clean, coarse, start))
                if len(batch_items) >= batch_size_i or done + len(batch_items) >= count:
                    flush_batch()
            except Exception as exc:
                msg = f"{row.get('id', row.get('clean_path'))}: {type(exc).__name__}: {exc}"
                errors.append(msg)
                print(f"[crop] skip {msg}", flush=True)
                traceback.print_exc(limit=1)
        flush_batch()

    fad: dict[str, float | None] = {"coarse": None, "flow": None}
    if fad_model is not None and len(fad_features["clean"]) >= 2:
        clean_emb = np.stack(fad_features["clean"], axis=0)
        for kind in ("coarse", "flow"):
            emb = np.stack(fad_features[kind], axis=0)
            fad[kind] = 100.0 * frechet_distance(emb, clean_emb)
    diagnostics = {
        "errors": errors,
        "fad_backend": fad_backend if fad_model is not None else "none",
        "clap_model_requested": clap_model if fad_backend == "clap" else None,
        "clap_model_resolved": resolved_clap_model,
    }
    return metric_rows, fad, diagnostics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MOSS tokenizer-flow reconstruction.")
    parser.add_argument("--runs_root", default=str(DEFAULT_RUNS_ROOT), help="Project logs root or one run dir.")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="pairs.jsonl with clean_path/coarse_path.")
    parser.add_argument("--output_dir", default=None, help="Output directory. Default: <latest_run>/eval/<ckpt>_<time>.")
    parser.add_argument("--config", default=None, help="Override model config yaml. Default: latest_run/train_config.yaml.")
    parser.add_argument("--checkpoint", default=None, help="Override checkpoint. Default: latest checkpoint in latest run.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--full_count", type=int, default=5)
    parser.add_argument("--crop_count", type=int, default=1000)
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Flow forward batch size for crop eval; also used as segment batch size for full examples.",
    )
    parser.add_argument("--save_crop_audio", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fad_backend", choices=["none", "encodec", "clap"], default="encodec")
    parser.add_argument("--clap_checkpoint", default=None, help="Optional local laion_clap checkpoint path.")
    parser.add_argument("--clap_model", default="HTSAT-base", help="laion_clap audio model name.")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    run_dir = _find_latest_run(Path(args.runs_root))
    checkpoint = Path(args.checkpoint).expanduser().resolve() if args.checkpoint else _find_latest_checkpoint(run_dir)
    config = Path(args.config).expanduser().resolve() if args.config else run_dir / "train_config.yaml"
    if args.output_dir:
        output_dir = Path(args.output_dir).expanduser().resolve()
    else:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        output_dir = run_dir / "eval" / f"{checkpoint.stem}_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[eval] run_dir={run_dir}")
    print(f"[eval] config={config}")
    print(f"[eval] checkpoint={checkpoint}")
    print(f"[eval] manifest={args.manifest}")
    print(f"[eval] output_dir={output_dir}", flush=True)

    cfg = OmegaConf.load(config)
    from scripts.moss_audio_tokenizer_flow.infer import load_model

    model = load_model(str(config), str(checkpoint), args.device)
    sample_rate = int(getattr(model, "sample_rate", cfg.model.get("sample_rate", 48000)))
    channels = int(getattr(model, "channels", cfg.model.get("channels", 2)))
    crop_length = int(getattr(model, "segment_length_samples", cfg.model.get("segment_length_samples", 65280)))

    rows = _read_manifest(Path(args.manifest).expanduser())
    rng.shuffle(rows)
    print(f"[eval] loaded {len(rows)} manifest rows; sample_rate={sample_rate}, channels={channels}, crop={crop_length}", flush=True)

    metadata = {
        "run_dir": str(run_dir),
        "config": str(config),
        "checkpoint": str(checkpoint),
        "manifest": str(Path(args.manifest).expanduser().resolve()),
        "output_dir": str(output_dir),
        "seed": args.seed,
        "steps": args.steps,
        "full_count": args.full_count,
        "crop_count": args.crop_count,
        "batch_size": args.batch_size,
        "sample_rate": sample_rate,
        "channels": channels,
        "crop_length": crop_length,
        "sigmos": "skipped_music_eval",
    }
    with (output_dir / "run_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
        f.write("\n")

    if args.full_count > 0:
        _process_full_examples(
            rows,
            model,
            args.device,
            output_dir,
            args.full_count,
            args.steps,
            sample_rate,
            channels,
            rng,
            args.batch_size,
        )

    metric_rows, fad, diagnostics = _process_crop_eval(
        rows,
        model,
        args.device,
        output_dir,
        args.crop_count,
        args.steps,
        sample_rate,
        channels,
        crop_length,
        rng,
        args.save_crop_audio,
        args.fad_backend,
        args.clap_checkpoint,
        args.clap_model,
        args.batch_size,
    )

    summary_rows, summary_json = _summary(metric_rows, fad)
    summary_json.update({"metadata": metadata, "diagnostics": diagnostics})
    _write_csv(output_dir / "metrics.csv", metric_rows)
    _write_csv(output_dir / "summary.csv", summary_rows)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary_json, f, ensure_ascii=False, indent=2)
        f.write("\n")
    _plot_summary(output_dir / "metrics_comparison.png", summary_rows)

    print("[eval] summary:")
    for row in summary_rows:
        print(json.dumps(row, ensure_ascii=False), flush=True)
    if diagnostics["errors"]:
        print(f"[eval] completed with {len(diagnostics['errors'])} skipped/error item(s); see summary.json", flush=True)
    print(f"[eval] wrote: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
