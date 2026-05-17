"""Build coarse↔source-clean pairs for flow training.

- ``manifest``: you already have clean originals and MOSS reconstructions in two trees.
- ``synthesize``: run MOSS-Audio-Tokenizer encode→decode; append one line to ``pairs.jsonl`` per success (``fcntl`` lock, multi-GPU safe).

Run from repo root::

    PYTHONPATH=. python scripts/moss_audio_tokenizer_flow/prepare.py synthesize \\
        --input_dir /path/to/clean_wavs \\
        --checkpoint /path/to/MOSS-Audio-Tokenizer-V2 \\
        --coarse_dir /path/to/recon_out \\
        --output_jsonl /path/to/pairs.jsonl

Single host, 8 GPUs (shard files across ``cuda:0``..``cuda:7``; manifest runs once afterwards)::

    PYTHONPATH=. python scripts/moss_audio_tokenizer_flow/prepare.py synthesize \\
        ... --num_gpus 8

Decode (MP3/ffmpeg) overlaps GPU inference::

    PYTHONPATH=. python scripts/moss_audio_tokenizer_flow/prepare.py synthesize \\
        ... --audio_workers 4 --prefetch_factor 4

``--audio_workers 0`` uses a prefetch thread instead of DataLoader subprocesses.

Or pass a newline-separated path list::

    PYTHONPATH=. python scripts/moss_audio_tokenizer_flow/prepare.py synthesize \\
        --paths_file /path/to/audio_paths.txt \\
        [--paths_base_for_rel /optional/root/for/output/nesting] \\
        ...
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import queue
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torchaudio
from torch.utils.data import DataLoader, Dataset

import torch.multiprocessing as mp

from scripts.moss_audio_tokenizer_flow.dataset import build_pair_manifest

AUDIO_EXTS = (".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aif", ".aiff")


def list_audio_files(root: Path) -> list[Path]:
    out: list[Path] = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
            out.append(p)
    return out


_PATH_LIST_LOG_EVERY = 50_000


def iter_audio_paths_lines(paths_file: Path):
    """Yield one path string per non-empty line; ``#`` starts a comment. Streaming, low memory."""
    with paths_file.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            yield line


def _resolve_path_entry(line: str, paths_file: Path) -> Path:
    """Normalize without ``Path.resolve()`` (avoids ``realpath`` per file on huge lists / slow FS)."""
    p = Path(line).expanduser()
    if not p.is_absolute():
        p = (paths_file.parent / p).absolute()
    else:
        p = p.absolute()
    return p


def _rel_under_input_dir(path: Path, input_dir: Path) -> Path:
    try:
        return path.absolute().relative_to(input_dir.absolute())
    except ValueError:
        return Path(path.name)


def _path_fingerprint(path: Path) -> str:
    return hashlib.sha1(str(path.absolute()).encode("utf-8", errors="surrogatepass")).hexdigest()


def _rel_from_absolute_path(path: Path) -> Path:
    """Stable unique output key for flat path lists.

    A paths_file can contain many files with the same basename from different
    directories. Using only ``path.name`` makes their reconstructions overwrite
    each other, which corrupts clean/coarse alignment. Keep the original stem
    readable, but include a hash of the absolute source path and shard it into
    subdirectories to avoid huge flat output dirs.
    """
    digest = _path_fingerprint(path)
    stem = path.stem[:120] if path.stem else "audio"
    return Path(digest[:2]) / digest[2:4] / f"{stem}.{digest}{path.suffix.lower()}"


def _collect_audio_items(
    input_dir: Path | None,
    paths_file: Path | None,
    paths_base_for_rel: Path | None,
) -> list[tuple[Path, Path]]:
    """List of ``(clean_path, rel_for_coarse_tree)`` aligned with ``infer_test`` nesting under ``coarse_dir``."""
    if paths_file is not None:
        paths_file = paths_file.expanduser().absolute()
        if not paths_file.is_file():
            raise FileNotFoundError(f"paths_file not found: {paths_file}")
        base = paths_base_for_rel.expanduser().absolute() if paths_base_for_rel else None
        items = []
        print(
            f"[paths] Scanning file list (no symlink resolve per line): {paths_file}",
            flush=True,
        )
        t0 = time.perf_counter()
        n = 0
        for line in iter_audio_paths_lines(paths_file):
            ap = _resolve_path_entry(line, paths_file)
            if base is not None:
                try:
                    rel = ap.relative_to(base)
                except ValueError as exc:
                    raise ValueError(f"{ap} is not under paths_base_for_rel={base}") from exc
            else:
                rel = _rel_from_absolute_path(ap)
            items.append((ap, rel))
            n += 1
            if n % _PATH_LIST_LOG_EVERY == 0:
                elapsed = time.perf_counter() - t0
                print(f"[paths] ... {n} lines ({elapsed:.1f}s)", flush=True)
        if not items:
            raise RuntimeError(f"No audio paths in {paths_file}")
        print(
            f"[paths] Indexed {len(items)} paths in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )
        return items
    if input_dir is None:
        raise ValueError("Specify either input_dir or paths_file.")
    idir = input_dir.expanduser().absolute()
    return [(p, _rel_under_input_dir(p, idir)) for p in list_audio_files(idir)]


def append_synth_pair_jsonl(
    output_jsonl: str | Path,
    clean_path: Path,
    rel: Path,
    coarse_path: Path,
    original_clean_path: Path,
) -> None:
    """Append one pairs row under an exclusive POSIX flock (multi-GPU safe)."""
    outp = Path(output_jsonl)
    outp.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "id": rel.with_suffix("").as_posix(),
        "clean_path": str(clean_path.absolute()),
        "original_clean_path": str(original_clean_path.absolute()),
        "coarse_path": str(coarse_path.absolute()),
        "clean_path_sha1": _path_fingerprint(original_clean_path),
    }
    line = json.dumps(row, ensure_ascii=False) + "\n"
    with outp.open("a", encoding="utf-8") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            f.write(line)
            f.flush()
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def _provenance_path(coarse_path: Path) -> Path:
    return coarse_path.with_suffix(coarse_path.suffix + ".source.json")


def _write_recon_provenance(coarse_path: Path, clean_path: Path, rel: Path) -> None:
    meta = {
        "clean_path": str(clean_path.absolute()),
        "clean_path_sha1": _path_fingerprint(clean_path),
        "rel": rel.as_posix(),
    }
    meta_path = _provenance_path(coarse_path)
    tmp = meta_path.with_suffix(meta_path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, sort_keys=True)
        f.write("\n")
    tmp.replace(meta_path)


def _recon_matches_clean_path(coarse_path: Path, clean_path: Path) -> bool:
    if not coarse_path.is_file() or coarse_path.stat().st_size == 0:
        return False
    meta_path = _provenance_path(coarse_path)
    if not meta_path.is_file():
        return False
    try:
        with meta_path.open("r", encoding="utf-8", errors="replace") as f:
            meta = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False
    return (
        meta.get("clean_path") == str(clean_path.absolute())
        and meta.get("clean_path_sha1") == _path_fingerprint(clean_path)
    )


def load_completed_clean_paths(output_jsonl: str | Path) -> set[str]:
    """Load completed original clean paths from a manifest only when provenance agrees."""
    outp = Path(output_jsonl)
    if not outp.is_file():
        return set()
    paths: set[str] = set()
    with outp.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            clean_path = row.get("original_clean_path", row.get("clean_path"))
            coarse_path = row.get("coarse_path")
            clean_path_sha1 = row.get("clean_path_sha1")
            if not isinstance(clean_path, str) or not clean_path:
                continue
            if not isinstance(coarse_path, str) or not coarse_path:
                continue
            if clean_path_sha1 != _path_fingerprint(Path(clean_path)):
                continue
            if _recon_matches_clean_path(Path(coarse_path), Path(clean_path)):
                paths.add(clean_path)
    return paths


def filter_items_by_completed_clean_paths(
    items: list[tuple[Path, Path]],
    completed_clean_paths: set[str],
) -> list[tuple[Path, Path]]:
    if not completed_clean_paths:
        return items
    return [(path, rel) for path, rel in items if str(path.absolute()) not in completed_clean_paths]


def _coarse_recon_path(coarse_out: Path, clean_path: Path, rel: Path, output_ext: str) -> Path:
    return coarse_out / rel.parent / f"{rel.stem}_recon{output_ext}"


def write_pairs_jsonl_for_synth_items(
    items: list[tuple[Path, Path]],
    coarse_out: Path,
    output_ext: str,
    output_jsonl: str | Path,
) -> int:
    """One JSONL row per item with a successful non-empty coarse reconstruction on disk."""
    coarse_out = coarse_out.absolute()
    outp = Path(output_jsonl)
    outp.parent.mkdir(parents=True, exist_ok=True)
    n_out = 0
    with outp.open("w", encoding="utf-8") as f:
        for clean_path, rel in items:
            coarse_path = _coarse_recon_path(coarse_out, clean_path, rel, output_ext)
            if not _recon_matches_clean_path(coarse_path, clean_path):
                continue
            if not clean_path.is_file() or clean_path.stat().st_size == 0:
                continue
            row = {
                "id": rel.with_suffix("").as_posix(),
                "clean_path": str(clean_path.absolute()),
                "original_clean_path": str(clean_path.absolute()),
                "coarse_path": str(coarse_path.absolute()),
                "clean_path_sha1": _path_fingerprint(clean_path),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n_out += 1
    return n_out


def save_audio(path: Path, wav: torch.Tensor, sample_rate: int) -> None:
    wav = wav.detach().cpu().float()
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    wav = wav.clamp(-1.0, 1.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    fmt = path.suffix.lower().lstrip(".") or "wav"
    torchaudio.save(str(path), wav, sample_rate, format=fmt)


def load_waveform(
    path: Path, target_sr: int, num_channels: int, max_duration_sec: float | None = None
) -> torch.Tensor:
    try:
        wav, sr = torchaudio.load(str(path))
    except Exception:
        import soundfile as sf

        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        wav = torch.from_numpy(np.transpose(data, [1, 0]))
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    if num_channels == 1:
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
    else:
        if wav.shape[0] == 1:
            wav = wav.repeat(num_channels, 1)
        elif wav.shape[0] > num_channels:
            wav = wav[:num_channels]
    wav = wav.clamp(-1.0, 1.0).float().contiguous()
    if max_duration_sec is not None and max_duration_sec > 0:
        lim = int(max_duration_sec * target_sr)
        if wav.shape[-1] > lim:
            wav = wav[..., :lim]
    return wav


def _trim_waveform_to_downsample_multiple(wav: torch.Tensor, downsample_rate: int) -> torch.Tensor | None:
    if downsample_rate <= 0:
        raise ValueError(f"downsample_rate must be > 0, got {downsample_rate}")
    usable = (wav.shape[-1] // downsample_rate) * downsample_rate
    if usable <= 0:
        return None
    if usable == wav.shape[-1]:
        return wav
    return wav[..., :usable].contiguous()


def _shard_items(items: list[tuple[Path, Path]], rank: int, world_size: int) -> list[tuple[Path, Path]]:
    return items[rank::world_size]


def _build_decode_jobs_from_items(
    items: list[tuple[Path, Path]],
    coarse_out: Path,
    output_ext: str,
) -> list[tuple[Path, Path, Path]]:
    """Jobs to decode: ``(audio_path, rel, out_path)``."""
    jobs: list[tuple[Path, Path, Path]] = []
    for path, rel in items:
        out_path = _coarse_recon_path(coarse_out, path, rel, output_ext)
        jobs.append((path, rel, out_path))
    return jobs


DecodeJobResult = tuple[Path, Path, Path, torch.Tensor | None, str | None]
SaveJob = tuple[Path, Path, Path, torch.Tensor, int]
_SKIP_EXISTING_TARGET = "__SKIP_EXISTING_TARGET__"


def _format_decode_error(path: Path, exc: Exception) -> str:
    msg = str(exc)
    if not msg:
        msg = repr(exc)
    return f"{path}: {type(exc).__name__}: {msg}"


class _PrefetchAudioWaveformDataset(Dataset):
    """CPU-side decode/resample inside DataLoader workers (overlaps with GPU inference in main process)."""

    def __init__(
        self,
        jobs: list[tuple[Path, Path, Path]],
        tgt_sr: int,
        n_ch: int,
        max_input_duration_sec: float | None,
        skip_existing: bool,
    ) -> None:
        self.jobs = jobs
        self.tgt_sr = tgt_sr
        self.n_ch = n_ch
        self.max_input_duration_sec = max_input_duration_sec
        self.skip_existing = skip_existing

    def __len__(self) -> int:
        return len(self.jobs)

    def __getitem__(self, idx: int) -> DecodeJobResult:
        path, rel, out_path = self.jobs[idx]
        if self.skip_existing and _recon_matches_clean_path(out_path, path):
            return path, rel, out_path, None, _SKIP_EXISTING_TARGET
        try:
            wav = load_waveform(path, self.tgt_sr, self.n_ch, self.max_input_duration_sec)
            return path, rel, out_path, wav, None
        except Exception as exc:
            return path, rel, out_path, None, _format_decode_error(path, exc)


def _collate_one_decode_job(
    batch: list[DecodeJobResult],
) -> DecodeJobResult:
    return batch[0]


def _make_dataloader_for_decode_jobs(
    jobs: list[tuple[Path, Path, Path]],
    *,
    tgt_sr: int,
    n_ch: int,
    audio_workers: int,
    prefetch_factor: int,
    max_input_duration_sec: float | None,
    skip_existing: bool,
) -> DataLoader:
    pw = max(int(audio_workers), 0)
    pf = max(int(prefetch_factor), 2) if pw > 0 else None
    return DataLoader(
        _PrefetchAudioWaveformDataset(jobs, tgt_sr, n_ch, max_input_duration_sec, skip_existing),
        batch_size=1,
        shuffle=False,
        num_workers=pw,
        prefetch_factor=pf if pw > 0 else None,
        persistent_workers=pw > 0,
        collate_fn=_collate_one_decode_job,
        pin_memory=torch.cuda.is_available(),
        multiprocessing_context=mp.get_context("spawn") if pw > 0 else None,
    )


def _decode_jobs_prefetch_iterator(
    jobs: list[tuple[Path, Path, Path]],
    *,
    tgt_sr: int,
    n_ch: int,
    prefetch_queue_size: int,
    max_input_duration_sec: float | None,
    skip_existing: bool,
):
    qs = max(int(prefetch_queue_size), 1)
    q_raw: queue.Queue = queue.Queue(maxsize=qs)
    _done_sentinel: object = object()

    def producer() -> None:
        try:
            for path, rel, out_path in jobs:
                if skip_existing and _recon_matches_clean_path(out_path, path):
                    q_raw.put((path, rel, out_path, None, _SKIP_EXISTING_TARGET))
                    continue
                try:
                    wav = load_waveform(path, tgt_sr, n_ch, max_input_duration_sec)
                    q_raw.put((path, rel, out_path, wav, None))
                except Exception as exc:
                    q_raw.put((path, rel, out_path, None, _format_decode_error(path, exc)))
        finally:
            q_raw.put(_done_sentinel)

    threading.Thread(target=producer, daemon=True).start()

    while True:
        item = q_raw.get()
        if item is _done_sentinel:
            break
        path, rel, out_path, wav, error = item
        yield path, rel, out_path, wav, error


def _decode_jobs_sequential_iterator(
    jobs: list[tuple[Path, Path, Path]],
    *,
    tgt_sr: int,
    n_ch: int,
    max_input_duration_sec: float | None,
    skip_existing: bool,
):
    for path, rel, out_path in jobs:
        if skip_existing and _recon_matches_clean_path(out_path, path):
            yield path, rel, out_path, None, _SKIP_EXISTING_TARGET
            continue
        try:
            wav = load_waveform(path, tgt_sr, n_ch, max_input_duration_sec)
            yield path, rel, out_path, wav, None
        except Exception as exc:
            yield path, rel, out_path, None, _format_decode_error(path, exc)


class _AsyncAudioWriter:
    """Write recon files and manifest rows off the GPU inference thread."""

    def __init__(
        self,
        *,
        tag: str,
        pairs_jsonl: Path | None,
        writer_workers: int,
        queue_size: int,
    ) -> None:
        self.tag = tag
        self.pairs_jsonl = pairs_jsonl
        self.n_workers = max(int(writer_workers), 0)
        self.errors: list[str] = []
        self._error_lock = threading.Lock()
        self._sentinel: object = object()
        self._queue: queue.Queue[SaveJob | object] | None = None
        self._threads: list[threading.Thread] = []
        if self.n_workers > 0:
            self._queue = queue.Queue(maxsize=max(int(queue_size), 1))
            for i in range(self.n_workers):
                t = threading.Thread(target=self._worker, name=f"{tag}-writer-{i}", daemon=True)
                t.start()
                self._threads.append(t)

    def submit(
        self,
        path: Path,
        rel: Path,
        out_path: Path,
        recon: torch.Tensor,
        sample_rate: int,
    ) -> None:
        if self._queue is None:
            self._write_one(path, rel, out_path, recon, sample_rate)
            return
        self._queue.put((path, rel, out_path, recon, sample_rate))

    def close(self) -> None:
        if self._queue is None:
            return
        self._queue.join()
        for _ in self._threads:
            self._queue.put(self._sentinel)
        for t in self._threads:
            t.join()

    def _worker(self) -> None:
        assert self._queue is not None
        while True:
            item = self._queue.get()
            try:
                if item is self._sentinel:
                    return
                path, rel, out_path, recon, sample_rate = item
                self._write_one(path, rel, out_path, recon, sample_rate)
            finally:
                self._queue.task_done()

    def _write_one(
        self,
        path: Path,
        rel: Path,
        out_path: Path,
        recon: torch.Tensor,
        sample_rate: int,
    ) -> None:
        try:
            save_audio(out_path, recon, sample_rate)
            _write_recon_provenance(out_path, path, rel)
            print(f"[{self.tag}]            -> {out_path}", flush=True)
            if self.pairs_jsonl is not None:
                append_synth_pair_jsonl(self.pairs_jsonl, path, rel, out_path, path)
        except Exception as exc:
            msg = f"{path}: {type(exc).__name__}: {exc}"
            with self._error_lock:
                self.errors.append(msg)
            print(f"[{self.tag}]            SAVE ERROR: {msg}", flush=True)
            traceback.print_exc()
            try:
                out_path.unlink(missing_ok=True)
                _provenance_path(out_path).unlink(missing_ok=True)
            except OSError:
                pass


def _infer_paths_on_device(
    ckpt: Path,
    coarse_out: Path,
    items: list[tuple[Path, Path]],
    *,
    output_ext: str,
    pairs_jsonl: Path | None,
    codec_chunk_duration: float | None,
    max_input_duration_sec: float | None,
    device: str,
    decode_first_n_quantizer_layers: int | None,
    skip_existing: bool,
    rank: int,
    world_size: int,
    audio_workers: int,
    prefetch_factor: int,
    writer_workers: int,
    save_queue_size: int,
) -> None:
    if device.startswith("cuda"):
        idx = torch.device(device).index
        if idx is not None:
            torch.cuda.set_device(idx)

    coarse_out_abs = coarse_out.absolute()
    tag = f"gpu{rank}" if world_size > 1 else "synthesize"
    jobs = _build_decode_jobs_from_items(items, coarse_out_abs, output_ext)

    if not jobs:
        return

    from transformers import AutoConfig, AutoModel

    config = AutoConfig.from_pretrained(str(ckpt), trust_remote_code=True)
    config.attention_implementation = "flash_attention_2"
    if hasattr(config, "compute_dtype"):
        config.compute_dtype = "bf16"
    model = AutoModel.from_pretrained(str(ckpt), trust_remote_code=True, config=config).eval()
    if hasattr(model, "set_attention_implementation"):
        model.set_attention_implementation("flash_attention_2")
    if hasattr(model, "set_compute_dtype"):
        model.set_compute_dtype("bf16")
    model = model.to(device)
    print(
        f"[{tag}] tokenizer attention_implementation="
        f"{getattr(model.config, 'attention_implementation', 'unknown')}",
        flush=True,
    )
    tgt_sr = int(model.sampling_rate)
    n_ch = int(model.config.number_channels)
    downsample_rate = int(model.config.downsample_rate)

    enc_extra: dict = {}
    dec_extra: dict = {}
    if codec_chunk_duration is not None:
        enc_extra["chunk_duration"] = codec_chunk_duration
        dec_extra["chunk_duration"] = codec_chunk_duration

    non_blocking = torch.cuda.is_available() and device.startswith("cuda")
    audio_workers_i = max(int(audio_workers), 0)
    prefetch_i = max(int(prefetch_factor), 1)

    if audio_workers_i > 0:
        iterable = _make_dataloader_for_decode_jobs(
            jobs,
            tgt_sr=tgt_sr,
            n_ch=n_ch,
            audio_workers=audio_workers_i,
            prefetch_factor=prefetch_i,
            max_input_duration_sec=max_input_duration_sec,
            skip_existing=skip_existing,
        )
    elif prefetch_i > 1:
        iterable = _decode_jobs_prefetch_iterator(
            jobs,
            tgt_sr=tgt_sr,
            n_ch=n_ch,
            prefetch_queue_size=prefetch_i,
            max_input_duration_sec=max_input_duration_sec,
            skip_existing=skip_existing,
        )
    else:
        iterable = _decode_jobs_sequential_iterator(
            jobs,
            tgt_sr=tgt_sr,
            n_ch=n_ch,
            max_input_duration_sec=max_input_duration_sec,
            skip_existing=skip_existing,
        )

    n_job = len(jobs)
    writer = _AsyncAudioWriter(
        tag=tag,
        pairs_jsonl=pairs_jsonl,
        writer_workers=writer_workers,
        queue_size=save_queue_size,
    )
    try:
        for k, (path, rel, out_path, wav, decode_error) in enumerate(iterable, start=1):
            try:
                if decode_error == _SKIP_EXISTING_TARGET:
                    print(f"[{tag} {k}/{n_job}] skip existing target before load: {out_path}", flush=True)
                    if pairs_jsonl is not None:
                        append_synth_pair_jsonl(pairs_jsonl, path, rel, out_path, path)
                    continue
                if decode_error is not None or wav is None:
                    print(f"[{tag} {k}/{n_job}] decode error: {decode_error}", flush=True)
                    try:
                        out_path.unlink(missing_ok=True)
                        _provenance_path(out_path).unlink(missing_ok=True)
                    except OSError:
                        pass
                    continue
                wav = _trim_waveform_to_downsample_multiple(wav, downsample_rate)
                if wav is None:
                    print(
                        f"[{tag} {k}/{n_job}] skip too short after trim-to-{downsample_rate}: {path}",
                        flush=True,
                    )
                    try:
                        out_path.unlink(missing_ok=True)
                        _provenance_path(out_path).unlink(missing_ok=True)
                    except OSError:
                        pass
                    continue
                print(f"[{tag} {k}/{n_job}] {rel}", flush=True)
                wav_b = wav.unsqueeze(0).to(device, non_blocking=non_blocking)
                with torch.inference_mode():
                    enc = model.encode(wav_b, return_dict=True, **enc_extra)
                    codes = enc.audio_codes
                    if decode_first_n_quantizer_layers is not None:
                        codes = codes[: int(decode_first_n_quantizer_layers)]
                    dec = model.decode(codes, return_dict=True, **dec_extra)
                    recon = dec.audio.squeeze(0).detach().float().cpu()
                writer.submit(path, rel, out_path, recon, tgt_sr)
            except Exception as exc:
                print(f"[{tag}]            ERROR: {path}: {exc}", flush=True)
                traceback.print_exc()
                try:
                    out_path.unlink(missing_ok=True)
                    _provenance_path(out_path).unlink(missing_ok=True)
                except OSError:
                    pass
    finally:
        writer.close()
    if writer.errors:
        print(f"[{tag}] async writer finished with {len(writer.errors)} error(s)", flush=True)

def _spawn_worker_entry(
    rank: int,
    ckpt_str: str,
    coarse_out_str: str,
    output_ext: str,
    pairs_jsonl_str: str,
    codec_chunk_duration: float | None,
    max_input_duration_spawn: float,
    decode_first_n: int | None,
    skip_existing: bool,
    world_size: int,
    audio_workers: int,
    prefetch_factor: int,
    writer_workers: int,
    save_queue_size: int,
    input_dir_str: str,
    paths_file_str: str,
    paths_base_str: str,
    global_shard_index: int,
    global_num_shards: int,
) -> None:
    ckpt = Path(ckpt_str)
    coarse_out = Path(coarse_out_str)
    device = f"cuda:{rank}"
    input_dir = Path(input_dir_str) if input_dir_str else None
    paths_file = Path(paths_file_str) if paths_file_str else None
    paths_base = Path(paths_base_str) if paths_base_str else None
    items_full = _collect_audio_items(input_dir, paths_file, paths_base)
    if global_num_shards > 1:
        items_full = _shard_items(items_full, global_shard_index, global_num_shards)
    shard = _shard_items(items_full, rank, world_size)
    if skip_existing and pairs_jsonl_str:
        completed_clean_paths = load_completed_clean_paths(pairs_jsonl_str)
        n_before = len(shard)
        shard = filter_items_by_completed_clean_paths(shard, completed_clean_paths)
        print(
            f"[worker {rank}] manifest skip: {n_before - len(shard)} / {n_before} "
            f"clean_path already in {pairs_jsonl_str}",
            flush=True,
        )
    max_input_duration_sec = None if max_input_duration_spawn < 0 else max_input_duration_spawn
    _infer_paths_on_device(
        ckpt,
        coarse_out,
        shard,
        output_ext=output_ext,
        pairs_jsonl=Path(pairs_jsonl_str),
        codec_chunk_duration=codec_chunk_duration,
        max_input_duration_sec=max_input_duration_sec,
        device=device,
        decode_first_n_quantizer_layers=decode_first_n,
        skip_existing=skip_existing,
        rank=rank,
        world_size=world_size,
        audio_workers=audio_workers,
        prefetch_factor=prefetch_factor,
        writer_workers=writer_workers,
        save_queue_size=save_queue_size,
    )


def run_moss_reconstruct(
    ckpt: Path,
    coarse_out: Path,
    *,
    audio_items: list[tuple[Path, Path]],
    input_dir: Path | None,
    paths_file: Path | None,
    paths_base_for_rel: Path | None,
    output_ext: str,
    pairs_jsonl: Path,
    codec_chunk_duration: float | None,
    max_input_duration_sec: float | None,
    device: str | None,
    decode_first_n_quantizer_layers: int | None,
    skip_existing: bool,
    num_gpus: int = 1,
    audio_workers: int = 0,
    prefetch_factor: int = 4,
    writer_workers: int = 1,
    save_queue_size: int = 2,
    global_shard_index: int = 0,
    global_num_shards: int = 1,
) -> None:
    """Encode→decode listed audios; write ``{stem}_recon{output_ext}`` under ``coarse_out``.

    ``audio_items`` is built once by the caller (avoid scanning a huge file list twice).
    With ``num_gpus > 1``, each worker re-reads the path list and shards round-robin.
    """
    coarse_out = coarse_out.absolute()
    coarse_out.mkdir(parents=True, exist_ok=True)
    items = audio_items
    if not items:
        print("[synthesize] no pending audio files after manifest skip", flush=True)
        return

    print(f"[synthesize] ckpt={ckpt}")
    if paths_file is not None:
        print(f"[synthesize] paths_file={paths_file.absolute()} ({len(items)} paths)")
        if global_num_shards > 1:
            print(
                f"[synthesize] global shard {global_shard_index}/{global_num_shards} "
                f"({len(items)} local paths)",
                flush=True,
            )
        if paths_base_for_rel is not None:
            print(f"[synthesize] paths_base_for_rel={paths_base_for_rel.absolute()}")
    else:
        assert input_dir is not None
        print(f"[synthesize] input_dir={input_dir.absolute()} ({len(items)} files)")
    print(f"[synthesize] coarse_dir={coarse_out}")
    print(f"[synthesize] pairs_jsonl (streaming append): {pairs_jsonl.absolute()}", flush=True)
    if max_input_duration_sec is not None and max_input_duration_sec > 0:
        print(
            f"[synthesize] truncate input to first {max_input_duration_sec:g}s before tokenizer",
            flush=True,
        )
    if codec_chunk_duration is None:
        print("[synthesize] codec: full-tensor encode/decode (no chunk_duration)")
    else:
        print(f"[synthesize] codec: streaming chunk_duration={codec_chunk_duration:g}s")
    audio_workers_i = max(int(audio_workers), 0)
    prefetch_i = max(int(prefetch_factor), 1)
    if audio_workers_i > 0:
        print(f"[synthesize] decode: DataLoader num_workers={audio_workers_i}, prefetch_factor={max(prefetch_i, 2)}")
    elif prefetch_i > 1:
        print(f"[synthesize] decode: prefetch-thread queue_depth={prefetch_i} (overlap with GPU)")
    else:
        print("[synthesize] decode: sequential (prefetch_factor=1)")
    writer_workers_i = max(int(writer_workers), 0)
    save_queue_i = max(int(save_queue_size), 1)
    if writer_workers_i > 0:
        print(
            f"[synthesize] save: async writer_workers={writer_workers_i}, queue_size={save_queue_i} per GPU",
            flush=True,
        )
    else:
        print("[synthesize] save: synchronous writer (writer_workers=0)", flush=True)

    ng = max(int(num_gpus), 1)
    if ng == 1:
        d = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        if d == "cuda":
            d = "cuda:0"
        print(f"[synthesize] device={d}")
        _infer_paths_on_device(
            ckpt,
            coarse_out,
            items,
            output_ext=output_ext,
            pairs_jsonl=pairs_jsonl,
            codec_chunk_duration=codec_chunk_duration,
            max_input_duration_sec=max_input_duration_sec,
            device=d,
            decode_first_n_quantizer_layers=decode_first_n_quantizer_layers,
            skip_existing=skip_existing,
            rank=0,
            world_size=1,
            audio_workers=audio_workers_i,
            prefetch_factor=prefetch_i,
            writer_workers=writer_workers_i,
            save_queue_size=save_queue_i,
        )
        return

    avail = torch.cuda.device_count()
    if avail < ng:
        raise RuntimeError(f"--num_gpus={ng} but only {avail} CUDA device(s) visible.")
    if not torch.cuda.is_available():
        raise RuntimeError("Multi-GPU synthesize requires CUDA.")

    print(f"[synthesize] num_gpus={ng} (spawn, round-robin file shard per rank)")
    in_dir_s = str(input_dir.absolute()) if input_dir is not None else ""
    pf_s = str(paths_file.absolute()) if paths_file is not None else ""
    pb_s = str(paths_base_for_rel.absolute()) if paths_base_for_rel is not None else ""
    max_input_spawn = -1.0 if max_input_duration_sec is None else float(max_input_duration_sec)
    mp.spawn(
        _spawn_worker_entry,
        args=(
            str(ckpt.resolve()),
            str(coarse_out),
            output_ext,
            str(pairs_jsonl.absolute()),
            codec_chunk_duration,
            max_input_spawn,
            decode_first_n_quantizer_layers,
            skip_existing,
            ng,
            audio_workers_i,
            prefetch_i,
            writer_workers_i,
            save_queue_i,
            in_dir_s,
            pf_s,
            pb_s,
            int(global_shard_index),
            int(global_num_shards),
        ),
        nprocs=ng,
        join=True,
    )


def cmd_manifest(args: argparse.Namespace) -> None:
    count = build_pair_manifest(args.clean_dir, args.coarse_dir, args.output_jsonl)
    print(f"Wrote {count} pairs to {args.output_jsonl}")


def cmd_synthesize(args: argparse.Namespace) -> None:
    if args.paths_base_for_rel is not None and args.paths_file is None:
        raise SystemExit("--paths_base_for_rel only applies with --paths_file.")
    num_gpus_arg = str(args.num_gpus).strip().lower()
    if num_gpus_arg == "auto":
        num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
    else:
        num_gpus = max(int(num_gpus_arg), 1)
    num_gpus = max(int(num_gpus), 1)
    if num_gpus > 1:
        if args.device is not None:
            raise SystemExit("--device is not used when --num_gpus > 1 (each rank uses cuda:rank).")
        sel_device = None
    else:
        sel_device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        if sel_device == "cuda":
            sel_device = "cuda:0"
    input_dir = Path(args.input_dir).absolute() if args.input_dir else None
    paths_file = Path(args.paths_file).absolute() if args.paths_file else None
    paths_base = Path(args.paths_base_for_rel).absolute() if args.paths_base_for_rel else None
    items = _collect_audio_items(input_dir, paths_file, paths_base)
    global_num_shards = max(int(args.global_num_shards), 1)
    global_shard_index = int(args.global_shard_index)
    if global_shard_index < 0 or global_shard_index >= global_num_shards:
        raise SystemExit(
            f"--global_shard_index must be in [0, {global_num_shards}); got {global_shard_index}"
        )
    if global_num_shards > 1:
        items = _shard_items(items, global_shard_index, global_num_shards)
    max_input_sec = None if args.max_input_duration_seconds <= 0 else float(args.max_input_duration_seconds)
    codec_chunk_duration = None if args.codec_chunk_duration <= 0 else float(args.codec_chunk_duration)
    pairs_out = Path(args.output_jsonl).absolute()
    pairs_out.parent.mkdir(parents=True, exist_ok=True)
    if not args.pairs_jsonl_append:
        pairs_out.write_text("", encoding="utf-8")
    if not args.no_skip_existing:
        completed_clean_paths = load_completed_clean_paths(pairs_out)
        n_before = len(items)
        items = filter_items_by_completed_clean_paths(items, completed_clean_paths)
        print(
            f"[synthesize] manifest skip: {n_before - len(items)} / {n_before} "
            f"clean_path already in {pairs_out}",
            flush=True,
        )
    run_moss_reconstruct(
        Path(args.checkpoint).absolute(),
        Path(args.coarse_dir).absolute(),
        audio_items=items,
        input_dir=input_dir,
        paths_file=paths_file,
        paths_base_for_rel=paths_base,
        output_ext=args.output_ext,
        pairs_jsonl=pairs_out,
        codec_chunk_duration=codec_chunk_duration,
        max_input_duration_sec=max_input_sec,
        device=sel_device,
        decode_first_n_quantizer_layers=args.decode_first_n_quantizer_layers,
        skip_existing=not args.no_skip_existing,
        num_gpus=num_gpus,
        audio_workers=args.audio_workers,
        prefetch_factor=args.prefetch_factor,
        writer_workers=args.writer_workers,
        save_queue_size=args.save_queue_size,
        global_shard_index=global_shard_index,
        global_num_shards=global_num_shards,
    )
    print(f"Finished streaming pairs to {pairs_out}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="MOSS tokenizer flow: manifests and synthetic coarse pairs.")
    sub = p.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("manifest", help="Only join existing clean_dir + coarse_dir into JSONL.")
    m.add_argument("--clean_dir", required=True)
    m.add_argument("--coarse_dir", required=True)
    m.add_argument("--output_jsonl", required=True)
    m.set_defaults(func=cmd_manifest)

    s = sub.add_parser(
        "synthesize",
        help="MOSS codec encode→decode (infer_test parity), then manifest (clean=input, coarse=*_recon).",
    )
    src = s.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--input_dir",
        default=None,
        help="Directory of clean/reference waveforms (recursive scan).",
    )
    src.add_argument(
        "--paths_file",
        default=None,
        help="UTF-8 file: one audio path per line; ``#`` comments; relative paths are resolved from this file's directory.",
    )
    s.add_argument(
        "--paths_base_for_rel",
        default=None,
        help="With --paths_file: strip this prefix to form output subpaths under coarse_dir (must contain every listed file).",
    )
    s.add_argument("--checkpoint", required=True, help="MOSS-Audio-Tokenizer HF folder or hub id.")
    s.add_argument(
        "--coarse_dir",
        required=True,
        help="Where to save reconstructions ({stem}_recon), mirroring subdirectory layout.",
    )
    s.add_argument("--output_jsonl", required=True, help="Pairs manifest; one line appended per successful recon.")
    s.add_argument(
        "--pairs_jsonl_append",
        action="store_true",
        help="Do not truncate output_jsonl at start (append to existing file).",
    )
    s.add_argument(
        "--output_ext",
        default=".mp3",
        help="Reconstruction suffix (passed to torchaudio.save format). Default: .mp3",
    )
    s.add_argument(
        "--codec_chunk_duration",
        type=float,
        default=10.0,
        help=(
            "Optional: stream MOSS encode/decode in N-second chunks (model chunk_duration). "
            "Default: 10. Use 0 to disable chunked tokenizer inference."
        ),
    )
    s.add_argument(
        "--max_input_duration_seconds",
        type=float,
        default=300.0,
        help="Load at most this many seconds of each file before the tokenizer (default 300). Use 0 to disable.",
    )
    s.add_argument(
        "--decode_first_n_quantizer_layers",
        type=int,
        default=None,
        help="If set, decode only the first N RVQ layers (coarser recon). Default: full decode.",
    )
    s.add_argument("--device", default=None, help="cuda | cuda:N | cpu (single-GPU only; default: auto).")
    s.add_argument(
        "--num_gpus",
        default="1",
        help="Number of GPUs on this machine for synthesize, or 'auto' to use torch.cuda.device_count() (default 1).",
    )
    s.add_argument(
        "--audio_workers",
        type=int,
        default=0,
        help="Torch DataLoader workers for CPU decode/resample (0 = prefetch thread + queue instead). "
        "Multi-GPU: total loader processes ≈ num_gpus × audio_workers.",
    )
    s.add_argument(
        "--prefetch_factor",
        type=int,
        default=4,
        help="If audio_workers>0: DataLoader prefetch_factor (min 2). If audio_workers==0 and >1: prefetch-thread queue depth.",
    )
    s.add_argument(
        "--writer_workers",
        type=int,
        default=1,
        help="Per-GPU threads for saving recon audio and appending JSONL (0 = synchronous save in inference loop).",
    )
    s.add_argument(
        "--save_queue_size",
        type=int,
        default=2,
        help="Per-GPU async save queue depth. Keep small for long clips because queued waveforms are CPU tensors.",
    )
    s.add_argument(
        "--global_shard_index",
        type=int,
        default=0,
        help="Machine-level shard index for multi-node runs; processes items[index::num_shards].",
    )
    s.add_argument(
        "--global_num_shards",
        type=int,
        default=1,
        help="Machine-level shard count for multi-node runs.",
    )
    s.add_argument(
        "--no_skip_existing",
        action="store_true",
        help="Re-run encode→decode even when clean_path is in output_jsonl or the target recon file already exists.",
    )
    s.set_defaults(func=cmd_synthesize)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
