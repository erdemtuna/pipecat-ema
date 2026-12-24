# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.3.0] - 2026-12-24

### Changed

- Requires EMA Lightning 1.3.0 or newer (`ema-lightning>=1.3.0,<2`). The service
  now uses EMA Lightning's `Stream.cancel()` to stop synthesis. An interruption,
  `EndFrame` or `CancelFrame` cancels the sentence's EMA stream: the wait for the
  next chunk ends at once instead of after the chunk in progress, and EMA
  Lightning drops the rest of that sentence's queued work. pipecat-ema's own
  producer thread and chunk queue are gone; loading the model and each chunk
  still run on worker threads, so the event loop never blocks. The public API is
  unchanged.
- Warmup is cancelled with the other streams when the pipeline ends or is
  cancelled, instead of running to the end in the background.

## [0.2.0] - 2026-12-21

### Changed

- Requires EMA Lightning 1.2.0 or newer (`ema-lightning>=1.2.0,<2`). EMA
  Lightning 1.2.0 raises its own floors to PyTorch 2.6 (CVE-2025-32434) and
  normalizer-tr 0.8, so pipecat-ema now installs with PyTorch 2.6 or newer. It
  also fixes a CPU stall where the first stream of a sentence paused after its
  first second; pipecat-ema gets the fix without code changes. The public API is
  unchanged.
- Warmup is documented as what it is: loading the model and synthesizing one
  short phrase, so the first real sentence does not pay for either.
- CI tests Pipecat 1.19.0, the latest release, instead of 1.18.0, alongside the
  minimum 1.12.0.

## [0.1.1] - 2026-12-18

### Added

- Python 3.14 support. `requires-python` is now `>=3.11, <3.15`, and CI tests
  Python 3.14 with Pipecat 1.12.0 and 1.18.0 on Ubuntu and Windows. 0.1.0
  stopped at 3.13 because EMA Lightning's README lists 3.11–3.13; its package
  allows 3.14, and it runs there with PyTorch's cp314 wheels.

## [0.1.0] - 2026-12-17

First release.

### Added

- `EMATTSService`, a Pipecat TTS service for EMA Lightning that runs the model
  locally and streams each sentence as 16-bit PCM while it is synthesized.
- `device` (`"auto"`, `"cpu"`, `"cuda"`, `"cuda:N"`) and `lightning` (CUDA
  graphs on a GPU). The model is loaded once per device and process and shared
  by every service; `load_model()` fetches it ahead of time.
- Background warmup when the pipeline starts (`warmup=True`), so the first reply
  does not wait for PyTorch and the model to load. The event loop never blocks.
- `EMATTSService.Settings` with `speed` and `seed`, changeable at runtime with
  `TTSUpdateSettingsFrame`.
- Output at the pipeline's sample rate: 48, 24, 16 or 8 kHz from EMA Lightning
  directly, other rates resampled by Pipecat.
- Interruptions stop synthesis after the chunk in progress; no audio is sent
  after an interruption.
- Failures to load or synthesize become non-fatal `ErrorFrame`s; the pipeline
  keeps running.
- On Pipecat 1.12–1.17 the service keeps the audio context alive while a
  sentence is synthesized, so a slow first chunk does not end the context early.
- Text goes to EMA Lightning as written; EMA Lightning normalizes it with
  normalizer-tr.
- Examples: `voice-agent-turkish.py` (Deepgram, OpenAI, EMA Lightning) and
  `speak-to-wav.py` (no API keys).
- Tested with Pipecat 1.12.0 and 1.18.0 on Python 3.11–3.13, Ubuntu and Windows.

[0.3.0]: https://github.com/erdemtuna/pipecat-ema/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/erdemtuna/pipecat-ema/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/erdemtuna/pipecat-ema/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/erdemtuna/pipecat-ema/releases/tag/v0.1.0
