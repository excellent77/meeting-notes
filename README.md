# Meeting Notes

Turn a meeting recording into a **speaker-labelled transcript** and **meeting minutes**, on your own computer.

Upload audio or video (or record from the microphone) in a small web app. Meeting Notes works out who spoke when, transcribes each person, lets you put real names on the speakers, and has a local LLM write the minutes. It remembers voices you have named, so in later meetings the same people are named automatically.

This project is a small, single-user version of the transcription pipeline from [MeetingMinutes](https://github.com/mtmatt/MeetingMinutes) (AGPL-3.0). See [Credits and licence](#credits-and-licence).

```
recording ─ffmpeg─► 16 kHz mono ─pyannote─► who spoke when ─► voice fingerprints ─► match remembered voices
                                                 │
                                                 └─► one-speaker segments ─Qwen3-ASR─► transcript ─Ollama─► minutes
```

## Features

- **Speaker separation**: [pyannote](https://github.com/pyannote/pyannote-audio) `speaker-diarization-community-1`, with an optional exact speaker count or a range.
- **Transcription**: [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B), strong on Mandarin and mixed Chinese/English. Chinese output is converted to Taiwan Traditional by default.
- **Voice memory**: named speakers are saved as voice fingerprints and recognised in later recordings.
- **Meeting minutes** from a local [Ollama](https://ollama.com) model: summary, discussion by topic, decisions, action items, and open questions.
- **Downloads**: `transcript.md`, `transcript.txt`, and `notes.md`.
- **Fully local**: audio, transcripts, and voices never leave your machine. The only network use is the first download of the models.

## Requirements

| | |
|---|---|
| OS | Linux (tested on Ubuntu with an RTX 5070 Ti, 16 GB). macOS and CPU-only should work but are slow and untested. |
| GPU | NVIDIA with about 8 GB of free VRAM for the speech models. The notes model runs afterwards. |
| Python | 3.10–3.12, managed by [uv](https://docs.astral.sh/uv/) |
| Ollama | running, with a model pulled: `ollama pull qwen3:14b` |
| Hugging Face | a free account and a *read* token, for the pyannote model (see below) |

ffmpeg does not need to be installed: a static build comes with the `imageio-ffmpeg` package.

## Installation

```bash
git clone https://github.com/excellent77/meeting-notes.git
cd meeting-notes
uv sync
```

`uv sync` installs PyTorch, pyannote.audio, qwen-asr, and Gradio into `.venv/`. The download is several GB.

### Hugging Face token (one time)

The speaker model is gated: it is free, but you must accept its conditions.

1. Log in to Hugging Face and accept the conditions at <https://hf.co/pyannote/speaker-diarization-community-1>.
2. Create a **Read** token at <https://hf.co/settings/tokens>.
3. Put the token in a file named `.env` in the project folder:
   ```bash
   echo "HF_TOKEN=hf_your_token_here" > .env
   ```
   Or run `uv run hf auth login` once to store it for every project on your computer.

`.env` is listed in `.gitignore`, so it is never committed. Check that it works:

```bash
uv run python -c "from meeting_notes import config; from meeting_notes.diarize import Diarizer; s=config.load(); Diarizer(s.diarization_model,'cpu',s.hf_token).load(); print('pyannote OK')"
```

| Error | Meaning |
|---|---|
| `401` / "Please log in" | No token was found. Check `.env`, or run `uv run hf auth whoami`. |
| `403` / "not in the authorized list" | The token works, but its account has not accepted the model's conditions. |

Without a token the app still transcribes, but every line gets the same unnamed speaker. The status line says why.

## Usage

```bash
uv run meeting-notes
```

Open <http://127.0.0.1:7860>. The first transcription takes about 20 s longer while the models load.

1. **Transcribe**: upload or record. If you know the number of speakers, enter it (or a range); this helps accuracy more than anything else. Put participants' names and technical terms in *Names and terms*. The speech model uses them as context.
2. **Speakers**: type real names in the *Name* column and press **Apply names**. With *Remember these voices* ticked, every named speaker with at least 5 s of speech is saved.
3. **Generate notes**: the minutes follow the meeting's language (Traditional Chinese or English) unless you pick one.
4. **Downloads**: the files are also kept in `data/meetings/<id>/`.

In later meetings, a remembered person is named automatically, shown as `auto: Alice (0.72)`, or suggested, shown as `suggest: Alice? (0.51)`. The **Voices** tab lists everyone remembered, and lets you forget a person.

## How speakers are told apart

1. **Speaker separation** (`diarize.py`): pyannote cuts the audio into short windows. A segmentation network decides who speaks in each window, including overlapping speech. Each piece gets a *speaker embedding*: a vector that is close for the same voice and far apart for different voices. The embeddings are clustered into speakers.
2. **Segment planning** (`segmenter.py`): turns by the same speaker less than 1 s apart are merged. Interjections under 0.3 s are absorbed into the surrounding turn. Anything over 30 s is split at its quietest point. Every segment has exactly one speaker, so the recognised text inherits its label.
3. **Voice fingerprints** (`voices.py`): for each speaker, up to 48 windows of 1–10 s are embedded and combined into one unit vector, weighted by length.
4. **Recognition** (`voicedb.py`): a new speaker's score against a person is the cosine similarity to that person's average voice or to one of their 20 latest samples, whichever is higher.
   - A score of 0.6 or more, at least 0.05 ahead of the runner-up, names the speaker automatically.
   - A score of 0.45 or more only suggests the name.
   - Each person is matched to at most one speaker per meeting.
   - Only names you apply are learned, so one wrong guess cannot snowball.

## Configuration

Settings come from environment variables or `.env`:

| Variable | Default | |
|---|---|---|
| `HF_TOKEN` | – | Hugging Face token for pyannote |
| `DEVICE` | `cuda:0` | `cpu` works, slowly |
| `ASR_MODEL` | `Qwen/Qwen3-ASR-1.7B` | |
| `ASR_BATCH_SIZE` | `16` | lower it if the GPU runs out of memory |
| `DIARIZATION_MODEL` | `pyannote/speaker-diarization-community-1` | changing it starts the voice memory afresh |
| `SCRIPT` | `zh-TW` | Chinese output: `zh-TW` (Taiwan Traditional), `zh-CN`, or `none` |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | |
| `OLLAMA_MODEL` | `qwen3:14b` | any Ollama chat model |
| `OLLAMA_CTX` | `32768` | context window. The app warns when a long meeting does not fit. |
| `VOICE_MATCH_THRESHOLD` | `0.6` | automatic naming |
| `VOICE_SUGGEST_THRESHOLD` | `0.45` | suggestions |
| `VOICE_MIN_SPEECH_SEC` | `5` | speakers with less speech are neither remembered nor matched |
| `MEETING_NOTES_DATA` | `./data` | voices and exports |
| `SOURCE_URL` | this repository | the source link in the app's footer (see licence) |

Models are downloaded once into the Hugging Face cache (`~/.cache/huggingface`). To store them elsewhere, set `HF_HOME` in your shell before starting the app.

## Project layout

| File | Role | Origin in MeetingMinutes |
|---|---|---|
| `meeting_notes/app.py` | Gradio UI | new |
| `meeting_notes/config.py` | settings | new |
| `meeting_notes/pipeline.py` | recording to transcript | `worker/mm_worker/pipeline.py` (`run_job`), simplified |
| `meeting_notes/diarize.py` | pyannote: turns and embeddings | `worker/mm_worker/diarize.py` |
| `meeting_notes/asr.py` | Qwen3-ASR | `worker/mm_worker/asr.py`, transformers backend only |
| `meeting_notes/audio.py` | ffmpeg decoding | `worker/mm_worker/audio.py`, decoding only |
| `meeting_notes/segmenter.py` | speaker turns to ASR segments | `worker/mm_worker/segmenter.py`, unchanged |
| `meeting_notes/textnorm.py` | Chinese script conversion, cleanup | `worker/mm_worker/textnorm.py`, unchanged |
| `meeting_notes/voices.py` | voice fingerprints | `worker/mm_worker/voices.py`, unchanged |
| `meeting_notes/voicedb.py` | remember and match voices | `backend/src/services/voices.ts`, ported to Python |
| `meeting_notes/notes.py` | minutes via Ollama | prompts from `backend/src/services/templates.ts`, `summarizer.ts` |

Each file's header says where it came from and what was changed.

Run the tests (no GPU or models needed):

```bash
uv run --group dev pytest
```

## Limitations

- One user, one recording at a time. There are no accounts, and nothing is meant to be exposed to the internet.
- Overlapping speech, very short replies, and people with similar voices are the usual sources of speaker errors.
- With an automatic speaker count, one person is sometimes split into two. Giving the count fixes it.
- Very long meetings may exceed the notes model's context; raise `OLLAMA_CTX` or use a model with a longer context.

## Credits and licence

Meeting Notes is derived from **[MeetingMinutes](https://github.com/mtmatt/MeetingMinutes)** by mtmatt and its contributors. The speech pipeline (`segmenter.py`, `textnorm.py` and `voices.py`, unchanged; `diarize.py`, `asr.py`, `audio.py` and `pipeline.py`, adapted), the voice-matching rules (ported from its backend), and the minutes prompt all come from it. Thank you! This project is not affiliated with or endorsed by MeetingMinutes' authors.

**Licence: [GNU Affero General Public License v3.0 or later](LICENSE)**, the same as MeetingMinutes, as its licence requires.

- Copyright © 2026 MeetingMinutes contributors (upstream code)
- Copyright © 2026 excellent77 (changes and new code)

In short, you may use, study, change, and share this software. If you share it, changed or not, you must include the source under the same licence. If you run a changed copy that other people use over a network, you must offer them its source (AGPL §13). The app's footer links to the source. Set `SOURCE_URL` to your own copy if you change it. There is no warranty.

### Models and libraries

The code licence does not cover the models. They are downloaded from their publishers under their own terms, and are not part of this repository:

| Component | Licence |
|---|---|
| [pyannote/speaker-diarization-community-1](https://hf.co/pyannote/speaker-diarization-community-1) | CC-BY-4.0, gated (accept the conditions on Hugging Face) |
| [Qwen/Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) | Apache-2.0 |
| [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B) via Ollama (default notes model) | Apache-2.0 |
| [pyannote.audio](https://github.com/pyannote/pyannote-audio) | MIT |
| [qwen-asr](https://pypi.org/project/qwen-asr/), [Gradio](https://www.gradio.app), PyTorch | Apache-2.0 / BSD-style |

If you use the speaker separation in research, please cite pyannote as its model card asks.
