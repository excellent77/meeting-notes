# Copyright (C) 2026 MeetingMinutes contributors
# Copyright (C) 2026 excellent77
# Derived from MeetingMinutes (https://github.com/mtmatt/MeetingMinutes),
# backend/src/services/voices.ts (identifySpeakers, score) (main branch, December 2026).
# Modified by excellent77, 2026-12: translated from TypeScript
#   to Python; profiles stored in a JSON file instead of SQLite.
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Remember voices across meetings: a JSON file of named people and their fingerprints.

A Python port of MeetingMinutes' backend/src/services/voices.ts (identifySpeakers):

- score(speaker, person) = cosine similarity to the closest of the person's 20
  most recent samples, or to their average voice, whichever is higher;
- at or above ``match`` and ahead of the runner-up by MARGIN -> named
  automatically ("auto"); from ``suggest`` up -> only suggested;
- each person goes to at most one speaker per meeting, closest pairs first;
- fingerprints from different embedding models are never compared;
- only names the user gives or confirms are learned (``remember``), so one wrong
  automatic match cannot snowball.
"""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

MARGIN = 0.05
SAMPLES_PER_PROFILE = 20


@dataclass
class Match:
    name: str
    score: float
    status: str  # "auto" | "suggested"


def _unit(v) -> Optional[np.ndarray]:
    a = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(a)
    return a / n if a.ndim == 1 and a.size and np.isfinite(n) and n > 1e-8 else None


def similarity(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    """Cosine similarity of unit vectors; None when they come from models of different sizes."""
    if a.shape != b.shape:
        return None
    return float(np.dot(a, b))


class VoiceDB:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.data = {"profiles": []}
        if self.path.is_file():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))

    # ------------------------------------------------------------ storage

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Write next to the file, then replace it: a crash never leaves half a file.
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".voices-", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self.data, f, ensure_ascii=False)
            os.replace(tmp, self.path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    @property
    def profiles(self) -> List[dict]:
        return self.data["profiles"]

    def find(self, name: str) -> Optional[dict]:
        key = name.strip().lower()
        return next((p for p in self.profiles if p["name"].strip().lower() == key), None)

    def summary(self) -> List[List]:
        return [[p["name"], len(p["samples"]), round(sum(s["speechSec"] for s in p["samples"]), 1)] for p in self.profiles]

    def forget(self, name: str) -> bool:
        p = self.find(name)
        if p is None:
            return False
        self.profiles.remove(p)
        self.save()
        return True

    # ------------------------------------------------------------ learning

    def remember(self, name: str, meeting_id: str, speaker: str, model: str, embedding, speech_sec: float) -> bool:
        """Keep a confirmed speaker's fingerprint as a sample of the person ``name``."""
        vec = _unit(embedding)
        name = name.strip()
        if vec is None or not name:
            return False
        # A speaker renamed to someone else is no longer a sample of the earlier person.
        for p in self.profiles:
            p["samples"] = [s for s in p["samples"] if not (s["meeting"] == meeting_id and s["speaker"] == speaker)]
        self.data["profiles"] = [p for p in self.profiles if p["samples"]]
        profile = self.find(name)
        if profile is None:
            profile = {"id": uuid.uuid4().hex, "name": name, "samples": []}
            self.profiles.append(profile)
        profile["samples"].append(
            {"meeting": meeting_id, "speaker": speaker, "model": model, "embedding": [round(float(x), 6) for x in vec], "speechSec": float(speech_sec)}
        )
        return True

    # ------------------------------------------------------------ matching

    def _voices_of(self, model: str) -> List[tuple]:
        out = []
        for p in self.profiles:
            samples = [np.asarray(s["embedding"], dtype=np.float64) for s in p["samples"] if s["model"] == model]
            samples = samples[-SAMPLES_PER_PROFILE:]
            if samples:
                centroid = _unit(np.mean(samples, axis=0))
                out.append((p, centroid, samples))
        return out

    @staticmethod
    def _score(voice: np.ndarray, centroid: Optional[np.ndarray], samples: List[np.ndarray]) -> Optional[float]:
        scores = [s for s in (similarity(voice, x) for x in ([centroid] if centroid is not None else []) + samples) if s is not None]
        return max(scores) if scores else None

    def identify(self, model: str, voices: Dict[str, dict], match: float, suggest: float, min_speech_sec: float) -> Dict[str, Match]:
        """speaker -> Match, for the speakers whose voice sounds like a remembered person."""
        people = self._voices_of(model)
        pairs = []
        for speaker, v in voices.items():
            if v.get("speechSec", 0) < min_speech_sec:
                continue
            voice = _unit(v.get("embedding"))
            if voice is None:
                continue
            scored = sorted(
                ((p, sc) for p, c, s in people if (sc := self._score(voice, c, s)) is not None),
                key=lambda x: -x[1],
            )
            for i, (p, sc) in enumerate(scored):
                if sc < suggest:
                    break
                # The closest other person: a near tie is never a sure match.
                runner_up = next((y for j, (_, y) in enumerate(scored) if j != i), -1.0)
                pairs.append((speaker, p, sc, runner_up))

        pairs.sort(key=lambda x: -x[2])
        out: Dict[str, Match] = {}
        used = set()
        for speaker, p, sc, runner_up in pairs:
            if speaker in out or p["id"] in used:
                continue
            used.add(p["id"])
            status = "auto" if sc >= match and sc - runner_up >= MARGIN else "suggested"
            out[speaker] = Match(p["name"], round(sc, 3), status)
        return out
