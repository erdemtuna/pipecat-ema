# Examples

Run the examples from a clone of the repository with [uv](https://docs.astral.sh/uv/).
The first run downloads the EMA Lightning weights (about 34 MB) from Hugging Face.

## Speak to a WAV file

[`speak-to-wav.py`](https://github.com/erdemtuna/pipecat-ema/blob/main/examples/speak-to-wav.py)
needs no API keys, microphone or speakers. It runs `EMATTSService` in a Pipecat
pipeline and writes what it says to `ema.wav`:

```sh
uv sync
uv run examples/speak-to-wav.py "Merhaba, bakiyeniz 2.500 TL."
```

Set `EMA_DEVICE` (`cpu`, `cuda`, `cuda:N`) to choose the device and `EMA_WAV`
for another output path.

## Turkish voice agent

[`voice-agent-turkish.py`](https://github.com/erdemtuna/pipecat-ema/blob/main/examples/voice-agent-turkish.py)
is a Turkish voice agent: Deepgram STT, an OpenAI LLM and EMA Lightning for TTS,
over Pipecat's SmallWebRTC transport. It greets you with a balance and a due
date, so you hear amounts and dates read aloud.

```sh
uv sync --group examples
cp examples/env.example .env    # fill in DEEPGRAM_API_KEY and OPENAI_API_KEY
uv run examples/voice-agent-turkish.py
```

Open http://localhost:7860/client and allow the microphone. Talk over the bot
to interrupt it.
[`env.example`](https://github.com/erdemtuna/pipecat-ema/blob/main/examples/env.example)
also sets `EMA_DEVICE` and `EMA_SPEED`.

On Linux without an NVIDIA GPU, install the CPU build of PyTorch into the
environment first; see
[Devices](https://github.com/erdemtuna/pipecat-ema/blob/main/docs/devices.md).
