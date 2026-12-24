# pipecat-ema

[![CI](https://github.com/erdemtuna/pipecat-ema/actions/workflows/ci.yml/badge.svg)](https://github.com/erdemtuna/pipecat-ema/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/pipecat-ema)](https://pypi.org/project/pipecat-ema/)
[![Python versions](https://img.shields.io/pypi/pyversions/pipecat-ema)](https://pypi.org/project/pipecat-ema/)
[![Apache-2.0 license](https://img.shields.io/github/license/erdemtuna/pipecat-ema)](https://github.com/erdemtuna/pipecat-ema/blob/main/LICENSE)

[EMA Lightning](https://github.com/canberk7/ema-lightning) Turkish text-to-speech
for [Pipecat](https://github.com/pipecat-ai/pipecat) voice agents. `EMATTSService`
runs the model locally, on CPU or GPU, and streams each sentence as it is
synthesized. No API keys, and no text or audio leaves the machine.

Community-maintained; not affiliated with Daily or the Pipecat team.

## Install

```sh
pip install pipecat-ema
```

Requires Python 3.11–3.14, `pipecat-ai>=1.12.0,<2` and `ema-lightning>=1.3.0,<2`,
which brings PyTorch 2.6 or newer. On Linux without an NVIDIA GPU, install the
CPU build of PyTorch first to skip about 1.5 GB of CUDA packages:

```sh
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install pipecat-ema
```

## Use

Put `EMATTSService` where the TTS goes in your pipeline:

```python
from pipecat_ema import EMATTSService

tts = EMATTSService(device="auto")  # "cpu", "cuda" or "cuda:N"

pipeline = Pipeline(
    [
        transport.input(),
        stt,
        user_aggregator,
        llm,
        tts,
        transport.output(),
        assistant_aggregator,
    ]
)
```

The model loads in the background when the pipeline starts; the first start
downloads the weights (about 34 MB) from
[Hugging Face](https://huggingface.co/canberkkkkkk/ema-lightning). When the user
interrupts, the service cancels EMA Lightning's stream for that sentence: its
remaining work is dropped and no more audio is sent.

## Run the example

[`voice-agent-turkish.py`](https://github.com/erdemtuna/pipecat-ema/blob/main/examples/voice-agent-turkish.py)
is a Turkish voice agent with Deepgram STT, OpenAI and EMA Lightning:

```sh
git clone https://github.com/erdemtuna/pipecat-ema.git
cd pipecat-ema
uv sync --group examples
cp examples/env.example .env    # fill in DEEPGRAM_API_KEY and OPENAI_API_KEY
uv run examples/voice-agent-turkish.py
```

Open http://localhost:7860/client and allow the microphone.
[`speak-to-wav.py`](https://github.com/erdemtuna/pipecat-ema/blob/main/examples/speak-to-wav.py)
needs no keys: it runs EMA Lightning in a pipeline and writes a WAV file.

## Why

EMA Lightning is a small Turkish TTS model (8.6M parameters) with a 0.92% word
error rate on Freya-TR-Eval. It runs offline on your own CPU or GPU. It reads
numbers, amounts, dates and abbreviations aloud itself through
[normalizer-tr](https://github.com/erdemtuna/normalizer-tr), so the LLM's text
goes to it as written. You do not need
[pipecat-normalizer-tr](https://github.com/erdemtuna/pipecat-normalizer-tr) with
it; that package is for TTS engines without Turkish normalization.

## Documentation

| Guide | Contents |
|---|---|
| [Usage](https://github.com/erdemtuna/pipecat-ema/blob/main/docs/usage.md) | Options, settings, text normalization, interruptions and errors |
| [Devices](https://github.com/erdemtuna/pipecat-ema/blob/main/docs/devices.md) | CPU and GPU, installing PyTorch, `lightning`, model loading and warmup |
| [Compatibility](https://github.com/erdemtuna/pipecat-ema/blob/main/docs/compatibility.md) | Supported versions, the Pipecat 1.12–1.17 context keepalive, word timestamps |
| [Examples](https://github.com/erdemtuna/pipecat-ema/blob/main/examples/README.md) | A voice agent and a WAV writer |
| [Contributing](https://github.com/erdemtuna/pipecat-ema/blob/main/CONTRIBUTING.md) | Development setup, checks and releases |

Tested with Pipecat v1.12.0 and v1.19.0. Report voice or reading problems to
[EMA Lightning](https://github.com/canberk7/ema-lightning/issues) and Pipecat
integration problems [here](https://github.com/erdemtuna/pipecat-ema/issues).
Changes are listed in the
[changelog](https://github.com/erdemtuna/pipecat-ema/blob/main/CHANGELOG.md).

## License

[Apache-2.0](https://github.com/erdemtuna/pipecat-ema/blob/main/LICENSE), like
EMA Lightning. Pipecat is BSD-2-Clause.
