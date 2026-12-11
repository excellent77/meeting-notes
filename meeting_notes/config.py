# Copyright (C) 2026 excellent77
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Settings, all from environment variables (a .env file next to the project is read too)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(ROOT / ".env")


def _float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else default


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    device: str
    hf_token: str | None
    diarization_model: str
    asr_model: str
    asr_batch_size: int
    max_segment_sec: float
    script: str
    ollama_url: str
    ollama_model: str
    ollama_ctx: int
    voice_match: float
    voice_suggest: float
    voice_min_speech_sec: float
    source_url: str


def load() -> Settings:
    data_dir = Path(os.environ.get("MEETING_NOTES_DATA", ROOT / "data")).expanduser().resolve()
    return Settings(
        data_dir=data_dir,
        device=os.environ.get("DEVICE", "cuda:0"),
        hf_token=os.environ.get("HF_TOKEN") or None,
        diarization_model=os.environ.get("DIARIZATION_MODEL", "pyannote/speaker-diarization-community-1"),
        asr_model=os.environ.get("ASR_MODEL", "Qwen/Qwen3-ASR-1.7B"),
        asr_batch_size=int(os.environ.get("ASR_BATCH_SIZE", "16")),
        max_segment_sec=_float("MAX_SEGMENT_SEC", 30.0),
        # zh-TW: Taiwan Traditional (s2twp); zh-CN: Simplified; none: as recognised.
        script=os.environ.get("SCRIPT", "zh-TW"),
        ollama_url=os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/"),
        ollama_model=os.environ.get("OLLAMA_MODEL", "qwen3:14b"),
        ollama_ctx=int(os.environ.get("OLLAMA_CTX", "32768")),
        # Same defaults as MeetingMinutes (cosine similarity of voice fingerprints).
        voice_match=_float("VOICE_MATCH_THRESHOLD", 0.6),
        voice_suggest=_float("VOICE_SUGGEST_THRESHOLD", 0.45),
        voice_min_speech_sec=_float("VOICE_MIN_SPEECH_SEC", 5.0),
        # AGPL section 13: people using a modified copy over a network must be offered its source.
        # If you change the code and let others use it, point this at your own copy.
        source_url=os.environ.get("SOURCE_URL", "https://github.com/excellent77/meeting-notes"),
    )
