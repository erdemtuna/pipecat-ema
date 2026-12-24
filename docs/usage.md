# Usage

## Setup

```python
from pipecat_ema import EMATTSService

tts = EMATTSService(
    device="auto",
    settings=EMATTSService.Settings(speed=1.0),
)
```

Place it between the LLM and `transport.output()`, like any Pipecat TTS service.
A complete agent is in
[`examples/voice-agent-turkish.py`](https://github.com/erdemtuna/pipecat-ema/blob/main/examples/voice-agent-turkish.py).

## Options

| Argument | Default | Meaning |
|---|---|---|
| `device` | `"auto"` | `"auto"` (CUDA when available, otherwise CPU), `"cpu"`, `"cuda"` or `"cuda:N"`. See [Devices](https://github.com/erdemtuna/pipecat-ema/blob/main/docs/devices.md). |
| `lightning` | `False` | On CUDA, compile the model and record CUDA graphs when it loads. Ignored on CPU. |
| `warmup` | `True` | Load the model and synthesize a short phrase in the background when the pipeline starts. |
| `model` | `None` | An `ema_lightning.EMA` you already loaded. `device` and `lightning` are then ignored. |
| `settings` | see below | Runtime-updatable settings. |
| `sample_rate` | the pipeline's | Output sample rate. EMA produces 48, 24, 16 and 8 kHz itself; any other rate is made at 48 kHz and resampled by Pipecat. |

Other `TTSService` arguments, such as `text_transforms`, `text_filters` and
`text_aggregation_mode`, are passed through. The service aggregates text into
sentences by default.

## Settings

`EMATTSService.Settings` adds two fields to Pipecat's `TTSSettings`:

| Field | Default | Meaning |
|---|---|---|
| `speed` | `1.0` | Speaking rate, from 0.25 to 4. |
| `seed` | `None` | A non-negative integer makes the audio reproducible. `None` picks a random seed for each sentence. |

Out-of-range values raise `ValueError` in the constructor. Change them while the
pipeline runs with a `TTSUpdateSettingsFrame`; the change applies from the next
sentence:

```python
from pipecat.frames.frames import TTSUpdateSettingsFrame

await worker.queue_frame(TTSUpdateSettingsFrame(delta=EMATTSService.Settings(speed=1.2)))
```

`model`, `voice` and `language` are reported as `ema-lightning`, `None` and
Turkish. EMA Lightning has one Turkish voice, so changing them has no effect
and logs a warning.

## Text normalization

EMA Lightning normalizes every text itself before synthesis: its frontend runs
[normalizer-tr](https://github.com/erdemtuna/normalizer-tr) with the `fallback`
ambiguity policy, which reads numbers, dates, times, money, units, abbreviations
and symbols aloud and leaves nothing unread
([EMA Lightning text guide](https://github.com/canberk7/ema-lightning/blob/main/docs/text.md)).
`EMATTSService` therefore passes the text as written. `"Bakiye 2.500 TL."` is
spoken as "bakiye iki bin beş yüz türk lirası".

Do not add
[pipecat-normalizer-tr](https://github.com/erdemtuna/pipecat-normalizer-tr) to
this service; the text would be normalized twice. That package is for TTS
engines without Turkish normalization, such as Piper.

EMA Lightning reads Markdown symbols aloud (`**Bakiye**` becomes "yıldız yıldız
bakiye yıldız yıldız"), so strip Markdown if your LLM produces it:

```python
from pipecat.utils.text.transforms import strip_markdown

tts = EMATTSService(text_transforms=[("*", strip_markdown)])
```

## Interruptions

Each sentence is streamed in chunks as EMA Lightning synthesizes it: about one
second of audio first, then up to four seconds at a time. The service waits for
each chunk on a worker thread, so the event loop never blocks. When the user
interrupts, the service cancels the sentence's EMA Lightning stream
(`Stream.cancel()`): the wait for the next chunk ends at once, EMA Lightning
drops the rest of that sentence's queued work after the batch it is computing,
and no audio is sent after the interruption. `EndFrame` and `CancelFrame` cancel
every stream in progress, including the warmup.

## Errors

The service never raises into the pipeline. If the model cannot load (for
example, the weights cannot be downloaded) or synthesis fails, it pushes a
non-fatal `ErrorFrame` and the turn is silent; the next sentence tries again.
Pipecat reports a context that ends without audio, and after three such
contexts in a row it marks the service unusable
(`max_consecutive_zero_audio_contexts`, a `TTSService` argument).

## Metrics

Time to first byte and TTS usage (characters) are reported when the pipeline
enables metrics.
