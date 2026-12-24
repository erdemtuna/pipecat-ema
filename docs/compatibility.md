# Compatibility

| | Versions |
|---|---|
| Pipecat | `>=1.12.0,<2`. CI tests 1.12.0 (the minimum) and 1.19.0 (the latest release). |
| EMA Lightning | `ema-lightning>=1.3.0,<2`. 1.3.0 added `Stream.cancel()`, which the service uses to stop synthesis on an interruption. |
| Python | 3.11–3.14. CI tests all four. EMA Lightning's README lists 3.11–3.13, but its package allows any version from 3.11, and it runs on 3.14 with PyTorch's cp314 wheels. |
| PyTorch | 2.6 or newer (EMA Lightning's floor since 1.2.0, for CVE-2025-32434), CPU or CUDA build. See [Devices](https://github.com/erdemtuna/pipecat-ema/blob/main/docs/devices.md). |
| Platforms | Linux, Windows and macOS, wherever PyTorch runs. CI runs on Ubuntu and Windows with CPU PyTorch. |

## Audio context keepalive on Pipecat 1.12–1.17

Pipecat 1.12–1.17 ends a TTS audio context when it receives nothing for
`stop_frame_timeout_s` (3 seconds by default), even while the service is still
working on the request. A cold model load is longer than that. Pipecat then
pushes `TTSStoppedFrame` early, and the audio that follows arrives outside its
context. `EMATTSService` refreshes the context while a sentence is being
synthesized, so the frames stay in order: `TTSStartedFrame`, the audio,
`TTSStoppedFrame`. Pipecat 1.18 and later no longer end a context while its
request is running; there the refresh is redundant and harmless.
`tests/test_tts.py` covers this on both versions.

## Word timestamps

Not emitted yet. EMA Lightning reports word timings (`Speech.words`) only from
`say()`, which returns the whole audio at once. `stream()`, which this service
uses so the first audio plays while the rest is synthesized, yields audio only.
The service pushes each sentence's text after its audio, as Pipecat does for
TTS services without word timestamps. If EMA Lightning adds word timings to
streaming, the service can push word-level `TTSTextFrame`s.

## Python 3.15

Python 3.15 is blocked by Pipecat: pipecat-ai depends on onnxruntime, which has
no CPython 3.15 wheels yet
([microsoft/onnxruntime#33271](https://github.com/microsoft/onnxruntime/issues/33271)).
