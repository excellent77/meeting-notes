# Copyright (C) 2026 MeetingMinutes contributors
# Copyright (C) 2026 excellent77
# Derived from MeetingMinutes (https://github.com/mtmatt/MeetingMinutes),
# worker/mm_worker/pipeline.py (run_job) (main branch, December 2026).
# Modified by excellent77, 2026-12: a single local function with no job queue,
#   playback files or server reporting; added transcript rendering.
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Recording -> speaker-labelled transcript (from MeetingMinutes pipeline.py run_job).

    decode -> diarization -> voice fingerprints -> segment planning -> batched ASR -> text

Each ASR segment belongs to one speaker, so the recognised text carries its
speaker label without any word-level alignment.
"""

from __future__ import annotations

import logging
from typing import Callable, Dict, List, Optional

import numpy as np

from . import audio, segmenter, textnorm, voices

log = logging.getLogger("meeting_notes.pipeline")

Progress = Callable[[float, str], None]


def _fingerprints(diarizer, wav: np.ndarray, sr: int, turns) -> Dict[str, dict]:
    try:
        return voices.fingerprints(wav, sr, voices.spans_by_speaker(turns), lambda clips: diarizer.embed(clips, sr))
    except Exception as e:  # Recognition is a bonus: never lose the transcript over it.
        log.warning("voice fingerprints failed, continuing without them: %s", e)
        return {}


def transcribe(
    path: str,
    transcriber,
    diarizer=None,
    diarizer_unavailable: Optional[str] = None,
    num_speakers: Optional[int] = None,
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
    language: Optional[str] = None,
    context: str = "",
    script: str = "zh-TW",
    max_segment_sec: float = 30.0,
    progress: Optional[Progress] = None,
) -> dict:
    """Transcribe one recording.

    Returns {"durationSec", "segments": [{start, end, speaker, text}], "speakers": [...],
    "voices": {speaker: {embedding, speechSec}}, "voiceModel", "diarization": {...}}.
    """
    report = progress or (lambda f, msg: None)
    report(0.0, "Decoding audio")
    wav = audio.decode_pcm(path)
    sr = audio.SAMPLE_RATE
    duration = len(wav) / sr
    energy = segmenter.frame_energy(wav, sr)

    turns = None
    fingerprints: Dict[str, dict] = {}
    if diarizer is None:
        diarization = {"status": "unavailable", "reason": diarizer_unavailable or "No diarizer."}
    else:
        diarization = {"status": "ok"}
        report(0.05, "Separating speakers")
        try:
            turns = diarizer.run(
                wav, sr,
                num_speakers=num_speakers, min_speakers=min_speakers, max_speakers=max_speakers,
                progress=lambda f: report(0.05 + 0.30 * f, "Separating speakers"),
            )
            if turns:
                report(0.35, "Voice fingerprints")
                fingerprints = _fingerprints(diarizer, wav, sr, turns)
        except Exception as e:  # Fall back to a transcript without speakers rather than failing.
            log.warning("diarization failed, continuing without speakers: %s", e)
            turns = None
            diarization = {"status": "failed", "reason": f"{type(e).__name__}: {e}"[:500]}

    if turns:
        plan = segmenter.plan_from_turns(turns, duration, energy=energy, max_len=max_segment_sec)
    else:
        plan = segmenter.plan_without_diarization(wav, sr, max_len=max_segment_sec)

    report(0.4, f"Transcribing {len(plan)} segments")
    clips = [segmenter.slice_audio(wav, s, sr) for s in plan]
    results = transcriber.transcribe(
        clips, sr, context=context, language=language,
        progress=lambda f: report(0.4 + 0.6 * f, f"Transcribing {len(plan)} segments"),
    ) if clips else []

    segments = []
    for seg, (_lang, text) in zip(plan, results):
        clean = textnorm.normalize(text, script)
        if clean:
            segments.append({"start": seg.start, "end": seg.end, "speaker": seg.speaker, "text": clean})

    # Speakers in order of first appearance, so "Speaker 1" talks first.
    speakers: List[str] = []
    for s in segments:
        if s["speaker"] and s["speaker"] not in speakers:
            speakers.append(s["speaker"])

    report(1.0, "Done")
    return {
        "durationSec": round(duration, 3),
        "segments": segments,
        "speakers": speakers,
        "voices": {k: v for k, v in fingerprints.items() if k in speakers},
        "voiceModel": getattr(diarizer, "voice_model", None),
        "diarization": {**diarization, "speakers": len(speakers)} if diarization["status"] == "ok" else diarization,
    }


# ---------------------------------------------------------------- rendering


def clock(sec: float) -> str:
    s = int(sec)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def default_names(speakers: List[str]) -> Dict[str, str]:
    return {spk: f"Speaker {i + 1}" for i, spk in enumerate(speakers)}


def render(segments: List[dict], names: Dict[str, str], markdown: bool = True) -> str:
    """One paragraph per speaker turn: consecutive segments of one speaker are joined."""
    blocks = []
    current = None
    for s in segments:
        who = names.get(s["speaker"], "") if s["speaker"] else ""
        if current and current["who"] == who:
            current["text"].append(s["text"])
            continue
        current = {"start": s["start"], "who": who, "text": [s["text"]]}
        blocks.append(current)
    lines = []
    for b in blocks:
        text = " ".join(b["text"])
        if markdown:
            head = f"**[{clock(b['start'])}] {b['who']}:**" if b["who"] else f"**[{clock(b['start'])}]**"
        else:
            head = f"[{clock(b['start'])}] {b['who']}:" if b["who"] else f"[{clock(b['start'])}]"
        lines.append(f"{head} {text}")
    return "\n\n".join(lines)
