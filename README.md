# whisper-cli

Live microphone → text transcription from the terminal, powered by
[MLX Whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper) on Apple Silicon.

It listens continuously, splits speech into utterances using a simple energy-based
voice-activity detector, and prints each transcribed utterance to **stdout** (and
optionally to a file) in near-real-time. It stops on its own after a stretch of
silence (5 s by default, see `--idle-timeout`), or when you press `Ctrl+C`.

## Requirements

- **Apple Silicon Mac** (the `mlx` runtime does not install on x86).
- [`uv`](https://docs.astral.sh/uv/) for environment management.
- A microphone. `ffmpeg` is **not** required — mic audio is fed to Whisper as raw
  samples, and `sounddevice` bundles PortAudio on macOS.

## Setup

```bash
cd whisper_cli
uv sync          # creates the venv, provisions Python 3.11, installs deps
```

## Usage

```bash
# Print transcription to stdout, Ctrl+C to stop
uv run whisper-cli

# Also write the transcript to a file (overwritten at start)
uv run whisper-cli -o transcript.txt

# List available input devices
uv run whisper-cli --list-devices

# Pick a device and tune the silence detector
uv run whisper-cli --device 1 --silence-duration 0.8

# Stop automatically after 10s of silence (0 = run until Ctrl+C)
uv run whisper-cli --idle-timeout 10
```

Run `uv run whisper-cli --help` for all options.

### Install as a global command

To call `whisper-cli` from anywhere (without `uv run`), drop the wrapper script into
`/usr/local/bin`:

```bash
sudo cp scripts/whisper-cli /usr/local/bin/whisper-cli
sudo chmod +x /usr/local/bin/whisper-cli
```

Then just:

```bash
whisper-cli
whisper-cli -o transcript.txt
```

The wrapper delegates to `uv run --project <checkout>`, so uv still manages the venv
and dependencies. If you move the project, point the wrapper at the new location via
the `WHISPER_CLI_HOME` environment variable (or edit `PROJECT_DIR` in the script).

## Model

Defaults to [`mlx-community/whisper-large-v3-mlx`](https://huggingface.co/mlx-community/whisper-large-v3-mlx),
forced to English. On first run the weights (~3.1 GB) are downloaded from Hugging Face
and cached under `~/.cache/huggingface`.

`large-v3` is the most accurate but also the **slowest** Whisper model, so per-utterance
latency is noticeable. If you want lower latency, pass a faster model:

```bash
uv run whisper-cli --model mlx-community/whisper-turbo
uv run whisper-cli --model mlx-community/whisper-medium.en-mlx
```

If speech comes in faster than the model can transcribe, older buffered audio is
dropped (with a one-line warning) to keep latency bounded rather than falling
further and further behind.

## Options

| Flag | Default | Description |
|------|---------|-------------|
| `-o, --output FILE` | — | Also write transcript to FILE (overwritten). |
| `--model` | `mlx-community/whisper-large-v3-mlx` | Model repo or local path. |
| `--language` | `en` | Language code to force. |
| `--device` | system default | Input device index or name. |
| `--list-devices` | — | List audio devices and exit. |
| `--silence-threshold` | `0.01` | RMS energy threshold for speech vs silence. |
| `--silence-duration` | `3.0` | Seconds of silence that ends an utterance. Higher values keep short pauses from splitting speech into tiny, low-confidence clips that get dropped. |
| `--max-utterance` | `30.0` | Max seconds before force-flushing an utterance. |
| `-q, --quiet` | — | Suppress stderr status messages. |
| `--debug` | — | Log each utterance's duration and why any segment was dropped. |

## Development

Lint and format checks use [ruff](https://docs.astral.sh/ruff/) (configured in `pyproject.toml`) and run in CI on every push to `main` and every PR:

```bash
./validate.sh         # check only (what CI runs)
./validate.sh --fix   # apply safe fixes and reformat, then check
```
