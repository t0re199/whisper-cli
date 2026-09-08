"""Thin wrapper over `mlx_whisper.transcribe` with hallucination filtering.

The heavy `mlx_whisper` import is done lazily inside `transcribe` so that
`--help` / `--list-devices` stay fast and don't pay the import cost.
"""

from __future__ import annotations

import sys

import numpy as np

# Common single-phrase hallucinations Whisper emits on silent / noise-only audio.
_HALLUCINATION_BLOCKLIST = {
    "you",
    "thank you.",
    "thank you",
    "thanks for watching.",
    "thanks for watching!",
    "thanks for watching",
    "please subscribe.",
    "bye.",
    ".",
}


class Transcriber:
    """Transcribes 16 kHz mono float32 numpy audio to text via MLX Whisper."""

    def __init__(
        self,
        model: str = "mlx-community/whisper-large-v3-mlx",
        language: str = "en",
        *,
        no_speech_threshold: float = 0.6,
        logprob_threshold: float = -1.0,
        debug: bool = False,
    ) -> None:
        self.model = model
        self.language = language
        self.no_speech_threshold = no_speech_threshold
        self.logprob_threshold = logprob_threshold
        self.debug = debug

    def _dbg(self, msg: str) -> None:
        if self.debug:
            print(f"[debug]   {msg}", file=sys.stderr, flush=True)

    def load(self) -> None:
        """Download (if needed) and load the model now, so the first real
        utterance isn't delayed. mlx-whisper caches the loaded model internally,
        so this warm-up call is reused by later `transcribe` calls."""
        # A short slice of silence is enough to trigger the model load + cache.
        self.transcribe(np.zeros(1600, dtype=np.float32))

    def transcribe(self, audio: np.ndarray) -> str:
        """Return cleaned transcript text for one utterance (may be empty)."""
        import mlx_whisper  # heavy import, kept lazy

        result = mlx_whisper.transcribe(
            audio,
            path_or_hf_repo=self.model,
            language=self.language,
            # Each utterance is independent -> avoids cross-chunk repetition loops.
            condition_on_previous_text=False,
            # fp16 defaults to True in mlx-whisper; no need to pass it.
        )
        return self._clean(result)

    def _clean(self, result: dict) -> str:
        """Drop hallucinated / low-confidence segments and join the rest."""
        segments = result.get("segments")
        if not segments:
            # No per-segment info; fall back to a blocklist check on the whole text.
            text = (result.get("text") or "").strip()
            if text.lower() in _HALLUCINATION_BLOCKLIST:
                self._dbg(f'dropped whole text (blocklist): "{text}"')
                return ""
            return text

        kept: list[str] = []
        for seg in segments:
            text = (seg.get("text") or "").strip()
            if not text:
                continue
            no_speech = seg.get("no_speech_prob", 0.0)
            if no_speech >= self.no_speech_threshold:
                self._dbg(f'seg dropped (no_speech_prob {no_speech:.2f}): "{text}"')
                continue
            avg_logprob = seg.get("avg_logprob", 0.0)
            if avg_logprob < self.logprob_threshold:
                self._dbg(f'seg dropped (avg_logprob {avg_logprob:.2f}): "{text}"')
                continue
            if text.lower() in _HALLUCINATION_BLOCKLIST:
                self._dbg(f'seg dropped (blocklist): "{text}"')
                continue
            kept.append(text)

        out = " ".join(kept).strip()
        if not out:
            self._dbg("transcript empty after cleaning")
        return out
