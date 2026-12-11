# Copyright (C) 2026 MeetingMinutes contributors
# Copyright (C) 2026 excellent77
# Derived from MeetingMinutes (https://github.com/mtmatt/MeetingMinutes),
# worker/mm_worker/audio.py (main branch, December 2026).
# Modified by excellent77, 2026-12: kept only decoding to 16 kHz mono;
#   removed probing, playback renditions, peaks and size limits.
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Decode any audio/video file to 16 kHz mono float32 with ffmpeg (from MeetingMinutes audio.py).

No system ffmpeg is needed: the static binary from the imageio-ffmpeg wheel is
used unless FFMPEG_BIN is set.
"""

from __future__ import annotations

import os
import subprocess

import numpy as np

SAMPLE_RATE = 16000

# Uploaded media is untrusted: ffmpeg may only open local files and real
# audio/video containers (no playlist/concat demuxers that pull in other files).
SAFE_FORMATS = (
    "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,mp3,wav,ogg,flac,aac,"
    "asf,amr,amrnb,amrwb,aiff,caf,avi,flv,mpegts,mpeg,m4v"
)
SAFE_INPUT = ["-protocol_whitelist", "file", "-format_whitelist", SAFE_FORMATS]


class MediaError(Exception):
    pass


def ffmpeg_bin() -> str:
    explicit = os.environ.get("FFMPEG_BIN")
    if explicit:
        return explicit
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def decode_pcm(path: str) -> np.ndarray:
    """The first audio stream as 16 kHz mono float32."""
    cmd = [
        ffmpeg_bin(), "-hide_banner", "-nostdin", "-loglevel", "error", *SAFE_INPUT,
        "-i", path, "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode(errors="replace").strip()[-500:]
        raise MediaError(f"Could not decode audio: {err or 'no audio stream'}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()
