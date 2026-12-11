# Copyright (C) 2026 excellent77
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Unit tests for the pure parts: segment planning, fingerprints, voice matching, rendering, notes prompt."""

import json

import numpy as np

from meeting_notes import notes, pipeline, segmenter, voices
from meeting_notes.voicedb import VoiceDB


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------- segmenter


def test_same_speaker_turns_merge_and_blips_are_absorbed():
    turns = [(0.0, 2.0, "A"), (2.5, 4.0, "A"), (4.1, 4.2, "B"), (4.3, 6.0, "A"), (7.0, 9.0, "B")]
    plan = segmenter.plan_from_turns(turns, duration=10.0, pad=0.0)
    assert [(s.speaker, s.start, s.end) for s in plan] == [("A", 0.0, 6.0), ("B", 7.0, 9.0)]


def test_long_turn_is_split_under_the_limit():
    plan = segmenter.plan_from_turns([(0.0, 70.0, "A")], duration=70.0, max_len=30.0, pad=0.0)
    assert len(plan) == 3 and all(s.duration <= 30.0 for s in plan) and all(s.speaker == "A" for s in plan)


# ---------------------------------------------------------------- fingerprints


def test_fingerprint_is_a_unit_vector_and_short_speakers_are_skipped():
    sr = 16000
    wav = np.zeros(sr * 20, dtype=np.float32)
    spans = {"A": [(0.0, 12.0)], "B": [(15.0, 15.5)]}
    fp = voices.fingerprints(wav, sr, spans, lambda clips: np.ones((len(clips), 4)))
    assert set(fp) == {"A"}
    assert abs(np.linalg.norm(fp["A"]["embedding"]) - 1) < 1e-5
    assert fp["A"]["speechSec"] == 12.0


# ---------------------------------------------------------------- voice db


def test_voice_matching_auto_suggest_and_one_person_per_speaker(tmp_path):
    db = VoiceDB(tmp_path / "voices.json")
    alice, bob = unit([1, 0, 0, 0]), unit([0, 1, 0, 0])
    db.remember("Alice", "m1", "SPEAKER_00", "model-x", alice, 30)
    db.remember("Bob", "m1", "SPEAKER_01", "model-x", bob, 30)
    db.save()
    db = VoiceDB(tmp_path / "voices.json")  # reload from disk
    new = {
        "SPEAKER_00": {"embedding": list(unit([0.95, 0.1, 0, 0])), "speechSec": 20},  # clearly Alice
        "SPEAKER_01": {"embedding": list(unit([0.9, 0.2, 0, 0])), "speechSec": 20},  # also Alice-like: Alice is taken
        "SPEAKER_02": {"embedding": list(unit([0.55, 0.0, 0.83, 0])), "speechSec": 20},  # weak Alice -> nothing left
        "SPEAKER_03": {"embedding": list(unit([0.0, 1.0, 0, 0])), "speechSec": 2},  # too short
    }
    found = db.identify("model-x", new, match=0.6, suggest=0.45, min_speech_sec=5)
    assert found["SPEAKER_00"].name == "Alice" and found["SPEAKER_00"].status == "auto"
    assert "SPEAKER_03" not in found
    assert all(m.name != "Alice" for k, m in found.items() if k != "SPEAKER_00")


def test_near_tie_is_only_suggested(tmp_path):
    db = VoiceDB(tmp_path / "voices.json")
    db.remember("Alice", "m1", "S0", "m", unit([1, 0.0, 0]), 30)
    db.remember("Carol", "m1", "S1", "m", unit([1, 0.05, 0]), 30)
    found = db.identify("m", {"X": {"embedding": list(unit([1, 0.02, 0])), "speechSec": 30}}, 0.6, 0.45, 5)
    assert found["X"].status == "suggested"


def test_other_models_are_never_compared_and_renaming_moves_the_sample(tmp_path):
    db = VoiceDB(tmp_path / "voices.json")
    db.remember("Alice", "m1", "S0", "model-a", unit([1, 0]), 30)
    assert db.identify("model-b", {"X": {"embedding": [1, 0], "speechSec": 30}}, 0.6, 0.45, 5) == {}
    db.remember("Dave", "m1", "S0", "model-a", unit([1, 0]), 30)  # same speaker renamed
    assert [p["name"] for p in db.profiles] == ["Dave"]
    db.save()
    assert json.loads((tmp_path / "voices.json").read_text())["profiles"][0]["name"] == "Dave"
    assert [p.name for p in tmp_path.iterdir()] == ["voices.json"]  # no temp file left behind


# ---------------------------------------------------------------- rendering and notes


def test_render_joins_consecutive_segments_of_a_speaker():
    segs = [
        {"start": 0.0, "end": 2, "speaker": "S0", "text": "大家好"},
        {"start": 2.0, "end": 4, "speaker": "S0", "text": "開始吧"},
        {"start": 65.0, "end": 70, "speaker": "S1", "text": "OK"},
    ]
    names = pipeline.default_names(["S0", "S1"])
    assert pipeline.render(segs, names, markdown=False) == "[00:00:00] Speaker 1: 大家好 開始吧\n\n[00:01:05] Speaker 2: OK"


def test_notes_request_and_think_stripping():
    sent = {}

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"message": {"content": "<think>hmm</think>\n# Notes"}}).encode()

    def opener(req, timeout):
        sent.update(json.loads(req.data))
        return Resp()

    prompt = notes.build_prompt("[00:00:00] Alice: hi", "Weekly", "2026-12-10", "00:30:00", ["Alice"])
    out = notes.generate("http://x", "qwen3:14b", prompt, "en", 8192, opener=opener)
    assert out == "# Notes"
    assert sent["model"] == "qwen3:14b" and sent["think"] is False and sent["options"]["num_ctx"] == 8192
    assert "Write in English." in sent["messages"][0]["content"]
    assert notes.fits("字" * 10000, 8192) is not None and notes.fits(prompt, 8192) is None


def test_auto_language_follows_the_transcript():
    assert notes.resolve_language("auto", "[00:00:00] Speaker 1: 我們今天討論 Kubernetes 的部署") == "zh-TW"
    assert notes.resolve_language("auto", "[00:00:00] Speaker 1: let's review the budget") == "en"
    assert notes.resolve_language("en", "全部中文") == "en"
