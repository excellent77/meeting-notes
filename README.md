# Meeting Notes

Upload (or record) a meeting → who spoke when → speaker-labelled transcript → meeting notes.
A small Gradio app built from the core pipeline of MeetingMinutes (AGPL-3.0); the *Layout* table names the file each module came from. Everything runs on this computer.

```
recording ─ffmpeg─► 16 kHz mono ─pyannote─► speaker turns ─► voice fingerprints ─► match remembered voices
                                              │
                                              └─► ASR segments (one speaker each) ─Qwen3-ASR─► transcript ─Ollama─► notes
```

## Setup

```bash
uv sync                       # Python 3.12 venv with torch, pyannote.audio, qwen-asr, gradio
cp .env.example .env          # then put your HF token in it (below)
uv run meeting-notes          # opens http://127.0.0.1:7860
```

**Speaker separation needs a free Hugging Face token** (one time):
1. Accept the conditions at <https://hf.co/pyannote/speaker-diarization-community-1>.
2. Create a *read* token at <https://hf.co/settings/tokens> and set `HF_TOKEN=hf_...` in `.env`.

Without it the app still transcribes, but without speakers (the status line says why).

The other models: Qwen3-ASR-1.7B is loaded from the Hugging Face cache (`~/.cache/huggingface`, downloaded once);
notes are written by Ollama (`ollama serve` must be running, with `qwen3:14b` pulled).

## Using it

1. **Transcribe** — upload audio or video. Give the number of speakers if you know it (or a range): it helps most.
   *Names and terms* is passed to the ASR model as context, so names and jargon come out right.
2. **Speakers** — type real names in the *Name* column and press *Apply names*. With *Remember these voices* ticked,
   each named speaker with at least 5 s of speech is saved, and later meetings name them automatically
   (`auto: Alice (0.72)`) or suggest them (`suggest: Alice? (0.51)`).
3. **Generate notes** — formal minutes: summary, discussion, decisions, action items, open questions.
4. **Downloads** — `transcript.md`, `transcript.txt`, `notes.md` (also saved in `data/meetings/<id>/`).

The *Voices* tab lists remembered people; *Forget* removes one.

## How speakers are told apart

- **Diarization** (`diarize.py`): pyannote community-1 cuts the audio into short windows, a neural
  segmentation model says who speaks in each (overlap included), each piece gets a speaker embedding (a voice
  "fingerprint": close for the same person, far apart for different people), and the embeddings are clustered into speakers.
- **Segment planning** (`segmenter.py`): same-speaker turns closer than 1 s are merged, blips under 0.3 s absorbed,
  anything over 30 s split at its quietest point. Each ASR segment has exactly one speaker, so the text inherits the label.
- **Voice memory** (`voices.py`, `voicedb.py`): per speaker, up to 48 windows of 1–10 s are embedded and averaged
  (length-weighted) into one unit vector. A new speaker's score against a person is the cosine similarity to the closest
  of their 20 latest samples or their average. ≥ 0.6 and ≥ 0.05 ahead of the runner-up → named automatically;
  ≥ 0.45 → suggested. Each person goes to at most one speaker per meeting. Only names you apply are learned.

## Settings (`.env`)

| Variable | Default | |
|---|---|---|
| `HF_TOKEN` | – | needed for pyannote |
| `DEVICE` | `cuda:0` | `cpu` works, slowly |
| `ASR_MODEL` | `Qwen/Qwen3-ASR-1.7B` | |
| `ASR_BATCH_SIZE` | `16` | lower it if the GPU runs out of memory |
| `DIARIZATION_MODEL` | `pyannote/speaker-diarization-community-1` | changing it starts the voice memory afresh |
| `SCRIPT` | `zh-TW` | Chinese output: `zh-TW` (Taiwan Traditional), `zh-CN`, `none` |
| `OLLAMA_URL` / `OLLAMA_MODEL` | `http://127.0.0.1:11434` / `qwen3:14b` | |
| `OLLAMA_CTX` | `32768` | context window; a long meeting may need more (the app warns) |
| `VOICE_MATCH_THRESHOLD` / `VOICE_SUGGEST_THRESHOLD` / `VOICE_MIN_SPEECH_SEC` | `0.6` / `0.45` / `5` | |
| `MEETING_NOTES_DATA` | `./data` | voices and exports |

## Layout

| File | From MeetingMinutes | Role |
|---|---|---|
| `meeting_notes/audio.py` | `worker/mm_worker/audio.py` (trimmed) | decode with ffmpeg |
| `meeting_notes/diarize.py` | `worker/mm_worker/diarize.py` | pyannote: turns and embeddings |
| `meeting_notes/asr.py` | `worker/mm_worker/asr.py` (transformers only) | Qwen3-ASR |
| `meeting_notes/segmenter.py`, `textnorm.py`, `voices.py` | unchanged | segments, text cleanup, fingerprints |
| `meeting_notes/voicedb.py` | port of `backend/src/services/voices.ts` | remember and match voices (JSON file) |
| `meeting_notes/notes.py` | prompt from `backend/src/services/templates.ts`, `summarizer.ts` | notes via Ollama |
| `meeting_notes/pipeline.py` | `worker/mm_worker/pipeline.py` (`run_job`) | the transcription flow |
| `meeting_notes/app.py` | new | Gradio UI |

Tests: `uv run pytest`.

## Licence

AGPL-3.0, as MeetingMinutes, from which most of the pipeline code is taken (see `LICENSE`).
If you distribute this app or offer it as a network service, its source must be available under the same licence.
