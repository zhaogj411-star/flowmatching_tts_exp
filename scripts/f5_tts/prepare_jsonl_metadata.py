#!/usr/bin/env python3
"""Build an F5-TTS raw.arrow dataset from metadata JSONL files."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from datasets.arrow_writer import ArrowWriter
from tqdm import tqdm

try:
    import orjson
except ImportError:  # pragma: no cover - fallback for portable use
    orjson = None


METADATA_ROOT = Path("/inspire/qb-ilm/project/embodied-multimodality/public/qywu/metadata_train")
DEFAULT_OUT_DIR = Path(
    "/inspire/qb-ilm2/project/embodied-multimodality/public/zhaoguojie/flowmatching_tts_exp/data/all_tts_data"
)
JSONL_NAMES = [
    "apple_podcast_ar.jsonl",
    "apple_podcast_at.jsonl",
    "apple_podcast_au_1.jsonl",
    "apple_podcast_au_2.jsonl",
    "apple_podcast_au_3.jsonl",
    "apple_podcast_br.jsonl",
    "apple_podcast_ca.jsonl",
    "apple_podcast_clkrmxiqco.jsonl",
    "apple_podcast_eg.jsonl",
    "bpan_movie_file.jsonl",
    "bpan_basketball.jsonl",
    "dedao.jsonl",
    "bpan_cross_talk.jsonl",
    "cartoon_20251212.jsonl",
    "douyin_100k_hour_by_video.jsonl",
    "apple_podcast_se.jsonl",
    "bili_20251108.jsonl",
    "apple_podcast_gb.jsonl",
    "archive_movie_audio.jsonl",
    "haitianruisheng_4.jsonl",
    "haitianruisheng_2_v2.jsonl",
    "haitianruisheng_1.jsonl",
    "apple_podcast_hk.jsonl",
    "apple_podcast_estwfiruchnonltzph.jsonl",
    "haitianruisheng_7.jsonl",
    "haitianruisheng_6.jsonl",
    "haitianruisheng_5.jsonl",
    "haitianruisheng_3_v3.jsonl",
    "haitianruisheng_8_v3.jsonl",
    "apple_podcast_josailczinplittrropkthmauavelyye.jsonl",
    "apple_podcast_vnjpidgrfrkemyptpededk.jsonl",
    "jamendo.jsonl",
    "tiktok_10m_by_video.jsonl",
    "rapbank_by_video.jsonl",
    "haitianruisheng_9_v3.jsonl",
    "xijing.jsonl",
    "speaker_vid_5m.jsonl",
    "maoer_fm.jsonl",
    "utube_20250904_04_video_to_audio.jsonl",
    "lanren_tingshu.jsonl",
    "microcosm_1_v1.jsonl",
    "qingting_fm.jsonl",
    "microcosm_v1.jsonl",
    "rchive_rss_podcast_v2.jsonl",
]

AUDIO_FIELDS = ("audio", "audio_path", "source_audio_path", "wav", "path", "audio_segment_path")


def _write_char_vocab(vocab_path: Path, vocab_set: set[str]) -> int:
    vocab = set(vocab_set)
    vocab.add(" ")
    vocab.discard("")
    vocab = {token for token in vocab if token == " " or not token.isspace()}

    with vocab_path.open("w", encoding="utf-8") as f:
        f.write(" \n")
        for token in sorted(vocab - {" "}):
            f.write(token + "\n")

    return len(vocab)


def _json_loads(data: bytes) -> Any:
    if orjson is not None:
        return orjson.loads(data)
    return json.loads(data)


def _json_dumps_text(value: Any) -> str:
    if orjson is not None:
        return orjson.dumps(value).decode("utf-8")
    return json.dumps(value, ensure_ascii=False)


def _text_from_obj(obj: dict[str, Any], text_field: str) -> str:
    value = obj.get(text_field)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return ""


def _audio_path_from_obj(obj: dict[str, Any], local_only: bool) -> str:
    for field in AUDIO_FIELDS:
        value = obj.get(field)
        if not isinstance(value, str):
            continue
        value = value.strip()
        if not value:
            continue
        if local_only and not value.startswith("/"):
            continue
        return value
    return ""


def _duration_from_obj(obj: dict[str, Any]) -> float | None:
    duration = obj.get("duration")
    if isinstance(duration, (int, float)):
        return float(duration)
    start = obj.get("start")
    end = obj.get("end")
    if isinstance(start, (int, float)) and isinstance(end, (int, float)):
        return float(end) - float(start)
    return None


def _jsonl_paths(metadata_root: Path, names: list[str]) -> list[Path]:
    paths = [metadata_root / name for name in names]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing JSONL files:\n" + "\n".join(missing))
    return paths


def _prepare_output_dir(out_dir: Path, overwrite: bool) -> Path:
    if out_dir.exists():
        if not overwrite:
            raise FileExistsError(f"{out_dir} already exists; pass --overwrite to replace it")
        shutil.rmtree(out_dir)
    tmp_dir = out_dir.with_name(f".{out_dir.name}.tmp.{os.getpid()}")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    return tmp_dir


def build_dataset(
    jsonl_paths: list[Path],
    out_dir: Path,
    text_field: str,
    min_duration: float,
    max_duration: float,
    local_audio_only: bool,
    check_audio_exists: bool,
    batch_size: int,
    overwrite: bool,
) -> dict[str, Any]:
    tmp_dir = _prepare_output_dir(out_dir, overwrite=overwrite)
    raw_arrow_path = tmp_dir / "raw.arrow"
    duration_path = tmp_dir / "duration.json"
    vocab_path = tmp_dir / "vocab.txt"
    stats_path = tmp_dir / "prepare_stats.json"

    stats: dict[str, Any] = {
        "jsonl_count": len(jsonl_paths),
        "text_field": text_field,
        "min_duration": min_duration,
        "max_duration": max_duration,
        "local_audio_only": local_audio_only,
        "check_audio_exists": check_audio_exists,
        "batch_size": batch_size,
        "json_backend": "orjson" if orjson is not None else "json",
        "seen": 0,
        "written": 0,
        "bad_json": 0,
        "missing_text": 0,
        "missing_audio": 0,
        "missing_audio_file": 0,
        "bad_duration": 0,
        "duration_too_short": 0,
        "duration_too_long": 0,
        "total_duration_seconds": 0.0,
        "per_file": {},
    }
    vocab_set: set[str] = set()
    batch: dict[str, list[Any]] = {"audio_path": [], "text": [], "duration": []}

    try:
        with ArrowWriter(path=raw_arrow_path.as_posix()) as writer, duration_path.open(
            "w", encoding="utf-8"
        ) as duration_file:
            duration_file.write('{"duration":[')
            first_duration = True

            def flush_batch() -> None:
                nonlocal first_duration
                if not batch["audio_path"]:
                    return
                writer.write_batch(batch)
                for duration in batch["duration"]:
                    if first_duration:
                        first_duration = False
                    else:
                        duration_file.write(",")
                    duration_file.write(_json_dumps_text(duration))
                batch["audio_path"].clear()
                batch["text"].clear()
                batch["duration"].clear()

            for jsonl_path in jsonl_paths:
                file_stats = {
                    "seen": 0,
                    "written": 0,
                    "bad_json": 0,
                    "missing_text": 0,
                    "missing_audio": 0,
                    "missing_audio_file": 0,
                    "bad_duration": 0,
                    "duration_too_short": 0,
                    "duration_too_long": 0,
                    "total_duration_seconds": 0.0,
                }
                stats["per_file"][jsonl_path.name] = file_stats
                file_size = jsonl_path.stat().st_size
                with jsonl_path.open("rb") as f, tqdm(
                    total=file_size,
                    desc=jsonl_path.name,
                    unit="B",
                    unit_scale=True,
                    mininterval=2.0,
                ) as bar:
                    for raw_line in f:
                        bar.update(len(raw_line))
                        stats["seen"] += 1
                        file_stats["seen"] += 1
                        try:
                            obj = _json_loads(raw_line)
                        except Exception:
                            stats["bad_json"] += 1
                            file_stats["bad_json"] += 1
                            continue

                        text = _text_from_obj(obj, text_field)
                        if not text:
                            stats["missing_text"] += 1
                            file_stats["missing_text"] += 1
                            continue

                        audio_path = _audio_path_from_obj(obj, local_only=local_audio_only)
                        if not audio_path:
                            stats["missing_audio"] += 1
                            file_stats["missing_audio"] += 1
                            continue
                        if check_audio_exists and not Path(audio_path).is_file():
                            stats["missing_audio_file"] += 1
                            file_stats["missing_audio_file"] += 1
                            continue

                        duration = _duration_from_obj(obj)
                        if duration is None or duration <= 0:
                            stats["bad_duration"] += 1
                            file_stats["bad_duration"] += 1
                            continue
                        if min_duration > 0 and duration < min_duration:
                            stats["duration_too_short"] += 1
                            file_stats["duration_too_short"] += 1
                            continue
                        if max_duration > 0 and duration > max_duration:
                            stats["duration_too_long"] += 1
                            file_stats["duration_too_long"] += 1
                            continue

                        batch["audio_path"].append(audio_path)
                        batch["text"].append(text)
                        batch["duration"].append(duration)
                        if len(batch["audio_path"]) >= batch_size:
                            flush_batch()
                        vocab_set.update(text)

                        stats["written"] += 1
                        file_stats["written"] += 1
                        stats["total_duration_seconds"] += duration
                        file_stats["total_duration_seconds"] += duration

                flush_batch()

            flush_batch()
            writer.finalize()
            duration_file.write("]}")

        stats["vocab_size"] = _write_char_vocab(vocab_path, vocab_set)

        stats["total_duration_hours"] = stats["total_duration_seconds"] / 3600
        stats["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
        stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        tmp_dir.replace(out_dir)
        return stats
    except Exception:
        print(f"\nFailed while writing {tmp_dir}; leaving it for inspection.", file=sys.stderr)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-root", type=Path, default=METADATA_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--text-field", default="prompt", help="JSONL field to write as Arrow text")
    parser.add_argument("--min-duration", type=float, default=0.3)
    parser.add_argument("--max-duration", type=float, default=30.0)
    parser.add_argument("--allow-remote-audio", action="store_true", help="Allow non-local audio paths such as qz_oss2://")
    parser.add_argument("--check-audio-exists", action="store_true", help="Stat every audio file before writing")
    parser.add_argument("--batch-size", type=int, default=10000, help="Rows to batch per Arrow write")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = _jsonl_paths(args.metadata_root, JSONL_NAMES)
    stats = build_dataset(
        jsonl_paths=paths,
        out_dir=args.out_dir,
        text_field=args.text_field,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        local_audio_only=not args.allow_remote_audio,
        check_audio_exists=args.check_audio_exists,
        batch_size=max(1, args.batch_size),
        overwrite=args.overwrite,
    )
    print(
        f"done: wrote {stats['written']} samples, "
        f"{stats['total_duration_seconds'] / 3600:.2f} hours, "
        f"vocab={stats['vocab_size']} to {args.out_dir}"
    )


if __name__ == "__main__":
    main()
