"""Command-line entry point: listen to the mic and print transcribed text."""

from __future__ import annotations

import argparse
import os
import sys
from contextlib import redirect_stderr, redirect_stdout
from typing import Optional, Union

from whisper_cli import __version__

DEFAULT_MODEL = "mlx-community/whisper-large-v3-mlx"


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="whisper-cli",
        description="Listen to the microphone and transcribe speech to text using "
        "MLX Whisper. Text goes to stdout by default; use -o to also write a file. "
        "Press Ctrl+C to stop.",
    )
    p.add_argument(
        "-o",
        "--output",
        metavar="FILE",
        help="Also write the transcript to FILE (overwritten at start).",
    )
    p.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="MLX Whisper model repo or local path (default: %(default)s). "
        "For lower latency try e.g. mlx-community/whisper-turbo.",
    )
    p.add_argument(
        "--language",
        default="en",
        help="Language code to force (default: %(default)s).",
    )
    p.add_argument(
        "--device",
        default=None,
        help="Input device index or name (see --list-devices). Default: system default.",
    )
    p.add_argument(
        "--list-devices",
        action="store_true",
        help="List available audio devices and exit.",
    )
    p.add_argument(
        "--silence-threshold",
        type=float,
        default=0.01,
        help="RMS energy threshold for speech vs silence (default: %(default)s).",
    )
    p.add_argument(
        "--silence-duration",
        type=float,
        default=5.0,
        help="Seconds of silence that ends an utterance (default: %(default)s). "
        "Higher values keep short pauses from splitting speech into tiny, "
        "low-confidence clips that get dropped.",
    )
    p.add_argument(
        "--max-utterance",
        type=float,
        default=30.0,
        help="Max seconds before force-flushing an utterance (default: %(default)s).",
    )
    p.add_argument(
        "--idle-timeout",
        type=float,
        default=15.0,
        help="Stop automatically after this many seconds of continuous silence. "
        "0 disables (run until Ctrl+C). Default: %(default)s.",
    )
    p.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress status messages on stderr.",
    )
    p.add_argument(
        "--debug",
        action="store_true",
        help="Log each utterance's duration and why any segment was dropped "
        "(min-utterance / no_speech / logprob / blocklist) to stderr.",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def _resolve_device(value: Optional[str]) -> Optional[Union[int, str]]:
    """Interpret --device as an int index when possible, else a name."""
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return value


def main(argv: Optional[list[str]] = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.list_devices:
        import sounddevice as sd

        print(sd.query_devices())
        return 0

    device = _resolve_device(args.device)

    def status(msg: str) -> None:
        if not args.quiet:
            print(msg, file=sys.stderr, flush=True)

    # Open the output file (truncate) before we start listening.
    out_file = None
    if args.output:
        try:
            out_file = open(args.output, "w", encoding="utf-8")
        except OSError as exc:
            print(f"error: cannot open output file: {exc}", file=sys.stderr)
            return 1

    # Imports that may fail on unsupported platforms / missing hardware.
    try:
        from whisper_cli.audio import mic_utterances
        from whisper_cli.transcriber import Transcriber
    except ImportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        print(
            "note: whisper-cli requires Apple Silicon (mlx) and sounddevice.",
            file=sys.stderr,
        )
        if out_file:
            out_file.close()
        return 1

    transcriber = Transcriber(
        model=args.model, language=args.language, debug=args.debug
    )

    # Load the model up front so the first utterance isn't delayed by download/load.
    # Silence the download/reconstruction progress bars (huggingface_hub / mlx) so
    # startup shows only the "Listening..." line.
    try:
        with open(os.devnull, "w") as devnull, redirect_stdout(devnull), redirect_stderr(devnull):
            transcriber.load()
    except KeyboardInterrupt:
        status("\nStopped.")
        if out_file:
            out_file.close()
        return 0
    except Exception as exc:  # noqa: BLE001 - surface a friendly message
        print(f"error: cannot load model: {exc}", file=sys.stderr)
        if out_file:
            out_file.close()
        return 1

    if args.idle_timeout > 0:
        stop_hint = (
            f"stops after {args.idle_timeout:g}s of silence, or press Ctrl+C"
        )
    else:
        stop_hint = "press Ctrl+C to stop"
    status(f"Listening... ({stop_hint})")

    exit_code = 0
    try:
        for utterance in mic_utterances(
            device=device,
            threshold=args.silence_threshold,
            silence_duration=args.silence_duration,
            max_utterance=args.max_utterance,
            idle_timeout=args.idle_timeout,
            quiet=args.quiet,
            debug=args.debug,
        ):
            text = transcriber.transcribe(utterance)
            if not text:
                continue
            print(text, flush=True)
            if out_file:
                out_file.write(text + "\n")
                out_file.flush()
        else:
            # Generator returned on its own: idle timeout elapsed.
            if args.idle_timeout > 0:
                status(f"\nStopped after {args.idle_timeout:g}s of silence.")
    except KeyboardInterrupt:
        status("\nStopped.")
    except Exception as exc:  # noqa: BLE001 - surface a friendly message
        print(f"error: {exc}", file=sys.stderr)
        exit_code = 1
    finally:
        if out_file:
            out_file.close()

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
