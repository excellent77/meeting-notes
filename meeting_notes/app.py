# Copyright (C) 2026 excellent77
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Gradio app: upload a recording -> speakers + transcript -> rename speakers -> meeting notes."""

from __future__ import annotations

import logging
import re
import threading
import uuid
from datetime import datetime
from pathlib import Path

import gradio as gr

from . import config, notes, pipeline
from .voicedb import VoiceDB

log = logging.getLogger("meeting_notes")
S = config.load()

LANGUAGES = {"Auto-detect": None, "Chinese": "Chinese", "English": "English", "Japanese": "Japanese", "Korean": "Korean", "Cantonese": "Cantonese"}
NOTE_LANGUAGES = {"Same as the meeting": "auto", "Traditional Chinese": "zh-TW", "English": "en"}
COLUMNS = ["Speaker", "Name", "Voice match", "Speech (s)"]
DEFAULT_NAME = re.compile(r"^Speaker \d+$")

# ------------------------------------------------------------------ models (loaded once, on first use)

_lock = threading.Lock()
_models: dict = {}


def models():
    with _lock:
        if "asr" not in _models:
            from .asr import Transcriber
            from .diarize import DiarizationUnavailable, Diarizer

            _models["asr"] = Transcriber(S.asr_model, S.device, batch_size=S.asr_batch_size)
            diarizer = Diarizer(S.diarization_model, S.device, S.hf_token)
            try:
                diarizer.load()
                _models["diarizer"], _models["why"] = diarizer, None
            except DiarizationUnavailable as e:
                log.warning("speaker separation unavailable: %s", e)
                _models["diarizer"], _models["why"] = None, str(e)
        return _models["asr"], _models["diarizer"], _models["why"]


def voicedb() -> VoiceDB:
    return VoiceDB(S.data_dir / "voices.json")


# ------------------------------------------------------------------ helpers


def _int(v):
    return int(v) if v and int(v) > 0 else None


def _rows(state: dict) -> list:
    r = state["result"]
    rows = []
    for spk in r["speakers"]:
        m = state["matches"].get(spk)
        match = ""
        if m:
            match = f"auto: {m['name']} ({m['score']:.2f})" if m["status"] == "auto" else f"suggest: {m['name']}? ({m['score']:.2f})"
        sec = r["voices"].get(spk, {}).get("speechSec", "")
        rows.append([spk, state["names"][spk], match, sec])
    return rows


def _export(state: dict) -> list:
    folder = S.data_dir / "meetings" / state["id"]
    folder.mkdir(parents=True, exist_ok=True)
    segs, names = state["result"]["segments"], state["names"]
    head = f"# {state['title']}\n\n{state['date']} · {pipeline.clock(state['result']['durationSec'])}\n\n"
    files = []
    (folder / "transcript.md").write_text(head + pipeline.render(segs, names, markdown=True) + "\n", encoding="utf-8")
    (folder / "transcript.txt").write_text(pipeline.render(segs, names, markdown=False) + "\n", encoding="utf-8")
    files += [str(folder / "transcript.md"), str(folder / "transcript.txt")]
    if state.get("notes"):
        (folder / "notes.md").write_text(state["notes"] + "\n", encoding="utf-8")
        files.append(str(folder / "notes.md"))
    return files


def _status(state: dict) -> str:
    r = state["result"]
    d = r["diarization"]
    if d["status"] == "ok":
        who = f"{d['speakers']} speakers"
    else:
        who = f"no speaker separation ({d['status']}: {d.get('reason', '')})"
    auto = sum(1 for m in state["matches"].values() if m["status"] == "auto")
    sugg = len(state["matches"]) - auto
    rec = f" · recognised by voice: {auto}, suggested: {sugg}" if state["matches"] else ""
    return f"✅ {pipeline.clock(r['durationSec'])} of audio · {len(r['segments'])} segments · {who}{rec}"


# ------------------------------------------------------------------ handlers


def on_transcribe(path, title, n, lo, hi, language, glossary, progress=gr.Progress()):
    if not path:
        raise gr.Error("Upload or record a recording first.")
    progress(0, desc="Loading models (first run takes a minute)")
    asr, diarizer, why = models()
    result = pipeline.transcribe(
        path, asr, diarizer, why,
        num_speakers=_int(n), min_speakers=_int(lo), max_speakers=_int(hi),
        language=LANGUAGES.get(language), context=glossary or "", script=S.script,
        max_segment_sec=S.max_segment_sec,
        progress=lambda f, msg: progress(f, desc=msg),
    )
    names = pipeline.default_names(result["speakers"])
    matches = {}
    if result["voices"] and result["voiceModel"]:
        found = voicedb().identify(result["voiceModel"], result["voices"], S.voice_match, S.voice_suggest, S.voice_min_speech_sec)
        for spk, m in found.items():
            matches[spk] = {"name": m.name, "score": m.score, "status": m.status}
            if m.status == "auto":
                names[spk] = m.name
    state = {
        "id": datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6],
        "title": (title or "").strip() or Path(path).stem,
        "date": datetime.now().strftime("%Y-%m-%d"),
        "result": result,
        "names": names,
        "matches": matches,
        "notes": "",
    }
    return state, _status(state), _rows(state), pipeline.render(result["segments"], names), _export(state), ""


def on_apply(state, table, remember):
    if not state:
        raise gr.Error("Transcribe a recording first.")
    rows = table.values.tolist() if hasattr(table, "values") else table
    for row in rows:
        spk, name = str(row[0]), str(row[1] or "").strip()
        if spk in state["names"] and name:
            state["names"][spk] = name
    msg = "Names applied."
    if remember:
        db = voicedb()
        r = state["result"]
        learned, short = [], []
        for spk, name in state["names"].items():
            if DEFAULT_NAME.match(name):
                continue
            v = r["voices"].get(spk)
            if not v or v["speechSec"] < S.voice_min_speech_sec or not r["voiceModel"]:
                short.append(name)
                continue
            if db.remember(name, state["id"], spk, r["voiceModel"], v["embedding"], v["speechSec"]):
                learned.append(name)
        db.save()
        if learned:
            msg += f" Voices remembered: {', '.join(learned)}."
        if short:
            msg += f" Not remembered (under {S.voice_min_speech_sec:g} s of speech, or no fingerprint): {', '.join(short)}."
    return state, msg, _rows(state), pipeline.render(state["result"]["segments"], state["names"]), _export(state), voicedb().summary()


def on_notes(state, note_language, progress=gr.Progress()):
    if not state:
        raise gr.Error("Transcribe a recording first.")
    segs = state["result"]["segments"]
    if not segs:
        raise gr.Error("The transcript is empty.")
    transcript = pipeline.render(segs, state["names"], markdown=False)
    participants = sorted({state["names"][s["speaker"]] for s in segs if s["speaker"]})
    prompt = notes.build_prompt(transcript, state["title"], state["date"], pipeline.clock(state["result"]["durationSec"]), participants)
    warning = notes.fits(prompt, S.ollama_ctx)
    if warning:
        gr.Warning(warning)
    progress(0.1, desc=f"Writing notes with {S.ollama_model}")
    lang = notes.resolve_language(NOTE_LANGUAGES.get(note_language, "auto"), transcript)
    state["notes"] = notes.generate(S.ollama_url, S.ollama_model, prompt, lang, S.ollama_ctx)
    return state, state["notes"], _export(state)


def on_forget(name):
    db = voicedb()
    if not db.forget(name or ""):
        gr.Warning(f"No remembered voice named {name!r}.")
    return db.summary()


# ------------------------------------------------------------------ UI


def build() -> gr.Blocks:
    with gr.Blocks(title="Meeting Notes") as ui:
        state = gr.State(None)
        gr.Markdown("# Meeting Notes\nRecording → who spoke when → transcript → meeting notes. Everything runs on this computer.")
        with gr.Tab("Meeting"):
            with gr.Row():
                with gr.Column(scale=3):
                    audio_in = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Recording (audio or video)")
                    title = gr.Textbox(label="Meeting title", placeholder="Defaults to the file name")
                    glossary = gr.Textbox(label="Names and terms (helps recognition)", placeholder="e.g. Alice, Kubernetes, 季報", lines=2)
                with gr.Column(scale=2):
                    n = gr.Number(label="Number of speakers (0 = automatic)", value=0, precision=0)
                    with gr.Row():
                        lo = gr.Number(label="At least", value=0, precision=0)
                        hi = gr.Number(label="At most", value=0, precision=0)
                    language = gr.Dropdown(list(LANGUAGES), value="Auto-detect", label="Spoken language")
                    go = gr.Button("Transcribe", variant="primary")
            status = gr.Markdown()
            gr.Markdown("### Speakers\nType real names in the **Name** column, then *Apply names*. Ticked: their voices are remembered for later meetings.")
            speakers = gr.Dataframe(headers=COLUMNS, datatype=["str", "str", "str", "number"], interactive=True, column_count=4, static_columns=[0, 2, 3])
            with gr.Row():
                remember = gr.Checkbox(value=True, label="Remember these voices")
                apply = gr.Button("Apply names")
            apply_msg = gr.Markdown()
            with gr.Accordion("Transcript", open=True):
                transcript = gr.Markdown(height=480)
            with gr.Row():
                note_language = gr.Dropdown(list(NOTE_LANGUAGES), value="Same as the meeting", label="Notes language")
                make_notes = gr.Button("Generate notes", variant="primary")
            notes_out = gr.Markdown()
            files = gr.File(label="Downloads", file_count="multiple", interactive=False)
        with gr.Tab("Voices"):
            gr.Markdown("People whose voices are remembered. A new meeting names them automatically when a voice matches.")
            profiles = gr.Dataframe(headers=["Name", "Recordings", "Speech (s)"], value=voicedb().summary(), interactive=False)
            with gr.Row():
                forget_name = gr.Textbox(label="Forget a person (name)")
                forget = gr.Button("Forget")
                refresh = gr.Button("Refresh")

        gr.Markdown(
            f"<small>Meeting Notes · Copyright © 2026 excellent77 and MeetingMinutes contributors · "
            f"Free software under the [GNU AGPL v3 or later](https://www.gnu.org/licenses/agpl-3.0.html), "
            f"with ABSOLUTELY NO WARRANTY · [Source code]({S.source_url}) · "
            f"Based on [MeetingMinutes](https://github.com/mtmatt/MeetingMinutes)</small>"
        )

        go.click(on_transcribe, [audio_in, title, n, lo, hi, language, glossary], [state, status, speakers, transcript, files, notes_out])
        apply.click(on_apply, [state, speakers, remember], [state, apply_msg, speakers, transcript, files, profiles])
        make_notes.click(on_notes, [state, note_language], [state, notes_out, files])
        forget.click(on_forget, [forget_name], [profiles])
        refresh.click(lambda: voicedb().summary(), None, [profiles])
    return ui


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    S.data_dir.mkdir(parents=True, exist_ok=True)
    build().queue(default_concurrency_limit=1).launch(server_name="127.0.0.1", allowed_paths=[str(S.data_dir)])


if __name__ == "__main__":
    main()
