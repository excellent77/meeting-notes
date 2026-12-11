# Copyright (C) 2026 MeetingMinutes contributors
# Copyright (C) 2026 excellent77
# Derived from MeetingMinutes (https://github.com/mtmatt/MeetingMinutes),
# worker/mm_worker/asr.py (main branch, December 2026).
# Modified by excellent77, 2026-12: transformers backend only (vLLM removed),
#   progress callback simplified.
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Speech recognition with Qwen3-ASR (from MeetingMinutes asr.py, transformers backend only)."""

from __future__ import annotations

import logging
import os
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

log = logging.getLogger("meeting_notes.asr")


def native_bf16(torch, device) -> bool:
    """Whether the GPU computes in bfloat16 itself (Ampere or later); older ones only emulate it."""
    try:
        major, _ = torch.cuda.get_device_capability(device)
    except Exception:
        return bool(torch.cuda.is_bf16_supported())
    return major >= 8


class Transcriber:
    def __init__(self, model: str, device: str, batch_size: int = 16, max_new_tokens: int = 512):
        self.model_name = model
        self.device = device
        self.batch_size = max(1, batch_size)
        self.max_new_tokens = max_new_tokens
        self._model = None

    def load(self):
        if self._model is not None:
            return self._model
        import torch
        from qwen_asr import Qwen3ASRModel

        chosen = os.environ.get("ASR_DTYPE", "").strip()
        if not chosen:
            chosen = "bfloat16"
            if str(self.device).startswith("cuda") and torch.cuda.is_available() and not native_bf16(torch, self.device):
                chosen = "float16"
        self._model = Qwen3ASRModel.from_pretrained(
            self.model_name,
            dtype=getattr(torch, chosen),
            device_map=self.device,
            max_inference_batch_size=self.batch_size,
            max_new_tokens=self.max_new_tokens,
        )
        return self._model

    def transcribe(
        self,
        clips: Sequence[np.ndarray],
        sr: int,
        context: str = "",
        language: Optional[str] = None,
        progress: Optional[Callable[[float], None]] = None,
    ) -> List[Tuple[str, str]]:
        """Transcribe clips in batches. Returns (language, text) per clip.

        ``context``: names and terms that help recognition (e.g. a glossary).
        """
        model = self.load()
        results: List[Tuple[str, str]] = []
        for i in range(0, len(clips), self.batch_size):
            batch = [(np.ascontiguousarray(c, dtype=np.float32), sr) for c in clips[i : i + self.batch_size]]
            out = model.transcribe(audio=batch, context=context, language=language)
            results.extend((r.language or "", r.text or "") for r in out)
            if progress is not None:
                progress(min(1.0, (i + len(batch)) / max(1, len(clips))))
        return results
