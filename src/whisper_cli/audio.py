"""Microphone capture with a simple energy-based VAD (voice activity detection).

`mic_utterances` opens a microphone stream and yields one numpy float32 array
(16 kHz mono, values in ~[-1, 1]) per detected utterance — i.e. a run of speech
bounded by silence. It is designed to feed directly into
`whisper_cli.transcriber.Transcriber`, which accepts numpy arrays at 16 kHz.

Threading model / backpressure:
    The PortAudio stream callback runs on its own (audio) thread and only pushes
    raw frames onto a bounded queue — it never blocks, so no audio is lost while
    the consumer is busy transcribing. The generator (running on the caller's
    thread) drains that queue and runs the VAD state machine. If the consumer
    falls behind and the queue fills, the oldest frames are dropped and a one-line
    warning is printed to stderr, rather than letting the queue grow without bound.
"""

from __future__ import annotations

import queue
import sys
from collections import deque
from typing import Iterator, Optional, Union

import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16000  # Whisper's native rate; feeding this avoids any resampling.
FRAME_MS = 30
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000  # 480 samples per frame


def _rms(frame: np.ndarray) -> float:
    """Root-mean-square energy of a float32 frame."""
    if frame.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(frame, dtype=np.float64))))


def mic_utterances(
    *,
    device: Optional[Union[int, str]] = None,
    threshold: float = 0.01,
    silence_duration: float = 3.0,
    max_utterance: float = 30.0,
    min_utterance: float = 0.3,
    pre_roll: float = 0.2,
    idle_timeout: Optional[float] = None,
    quiet: bool = False,
    debug: bool = False,
) -> Iterator[np.ndarray]:
    """Yield one float32 numpy array per detected utterance.

    Args:
        device: Input device index or name (passed to sounddevice). None = default.
        threshold: RMS energy above which a frame counts as speech (float32 [-1,1]).
        silence_duration: Seconds of continuous silence that ends an utterance.
        max_utterance: Hard cap (seconds) that force-flushes run-on speech.
        min_utterance: Utterances shorter than this (seconds) are dropped as noise.
        pre_roll: Seconds of pre-speech audio to prepend so word onsets aren't clipped.
        idle_timeout: If set, stop iterating after this many seconds of continuous
            silence (no speech). None or <= 0 disables the timeout.
        quiet: Suppress the stderr "audio dropped" backpressure warning.
        debug: Log each utterance's duration and whether it was kept or dropped as
            too short (< min_utterance) to stderr, prefixed "[debug]".
    """
    silence_frames_needed = max(1, round(silence_duration * 1000 / FRAME_MS))
    max_frames = max(1, round(max_utterance * 1000 / FRAME_MS))
    min_samples = int(min_utterance * SAMPLE_RATE)
    pre_roll_frames = max(0, round(pre_roll * 1000 / FRAME_MS))
    idle_frames_needed = (
        round(idle_timeout * 1000 / FRAME_MS)
        if idle_timeout is not None and idle_timeout > 0
        else None
    )

    # Bound the raw-frame queue at ~30 s of audio so a slow consumer can't grow it
    # without limit. maxsize is in frames.
    raw_q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=max(max_frames, 1000))
    dropped_warned = False

    def callback(indata, frames, time_info, status):  # noqa: ANN001 - sounddevice API
        nonlocal dropped_warned
        # indata is (frames, channels) float32; we requested mono.
        frame = indata[:, 0].copy()
        try:
            raw_q.put_nowait(frame)
        except queue.Full:
            # Drop the oldest frame to make room (backpressure: bounded latency).
            try:
                raw_q.get_nowait()
            except queue.Empty:
                pass
            try:
                raw_q.put_nowait(frame)
            except queue.Full:
                pass
            if not dropped_warned and not quiet:
                print(
                    "warning: audio dropped (transcription falling behind)",
                    file=sys.stderr,
                    flush=True,
                )
                dropped_warned = True

    pre_roll_buf: "deque[np.ndarray]" = deque(maxlen=pre_roll_frames)
    speech: list[np.ndarray] = []
    in_speech = False
    trailing_silence = 0
    idle_silence = 0  # consecutive silent frames while not in speech (for idle_timeout)

    stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=FRAME_SAMPLES,
        device=device,
        callback=callback,
    )

    utt_count = 0

    def _flush() -> Optional[np.ndarray]:
        nonlocal speech, in_speech, trailing_silence, utt_count
        utterance = np.concatenate(speech) if speech else np.empty(0, dtype=np.float32)
        speech = []
        in_speech = False
        trailing_silence = 0
        seconds = utterance.size / SAMPLE_RATE
        if utterance.size >= min_samples:
            utt_count += 1
            if debug:
                print(
                    f"[debug] utterance #{utt_count}: {seconds:.2f}s audio, kept",
                    file=sys.stderr,
                    flush=True,
                )
            return utterance
        if debug and utterance.size > 0:
            print(
                f"[debug] utterance: {seconds:.2f}s audio, "
                f"DROPPED (shorter than min-utterance {min_utterance:.2f}s)",
                file=sys.stderr,
                flush=True,
            )
        return None

    with stream:
        while True:
            try:
                frame = raw_q.get(timeout=0.1)
            except queue.Empty:
                # Idle tick: lets KeyboardInterrupt propagate promptly.
                continue

            if _rms(frame) >= threshold:
                idle_silence = 0
                if not in_speech:
                    in_speech = True
                    # Prepend the pre-roll ring buffer so the word onset isn't clipped.
                    speech.extend(pre_roll_buf)
                    pre_roll_buf.clear()
                speech.append(frame)
                trailing_silence = 0
                if len(speech) >= max_frames:
                    out = _flush()
                    if out is not None:
                        yield out
            else:
                if in_speech:
                    speech.append(frame)  # keep trailing silence inside the utterance
                    trailing_silence += 1
                    if trailing_silence >= silence_frames_needed:
                        out = _flush()
                        if out is not None:
                            yield out
                else:
                    # Maintain the pre-roll ring buffer during silence.
                    pre_roll_buf.append(frame)
                    # Stop after a stretch of continuous silence, if requested.
                    if idle_frames_needed is not None:
                        idle_silence += 1
                        if idle_silence >= idle_frames_needed:
                            return
