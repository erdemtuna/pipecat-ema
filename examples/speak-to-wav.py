#
# Copyright (c) 2026, Erdem Tuna
#
# SPDX-License-Identifier: Apache-2.0
#

"""Speak Turkish text with EMA Lightning in a Pipecat pipeline and save it as a WAV file.

Needs no API keys, microphone or speakers::

    uv run examples/speak-to-wav.py "Merhaba, bakiyeniz 2.500 TL."

The first run downloads the EMA Lightning weights from Hugging Face. Set
EMA_DEVICE to ``cpu``, ``cuda`` or ``cuda:N`` to choose where the model runs.
"""

import asyncio
import os
import sys
import wave

from pipecat.frames.frames import EndFrame, TTSAudioRawFrame, TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.workers.runner import WorkerRunner

from pipecat_ema import EMATTSService

SAMPLE_RATE = 24000
TEXT = "Merhaba! Bakiyeniz 2.500 TL, son ödeme tarihi 05.03.2026, saat 14:30."


class AudioCollector(FrameProcessor):
    """Collects the audio the TTS service pushes downstream."""

    def __init__(self):
        super().__init__()
        self.audio = bytearray()

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TTSAudioRawFrame):
            self.audio.extend(frame.audio)
        await self.push_frame(frame, direction)


async def main():
    text = " ".join(sys.argv[1:]) or TEXT
    path = os.getenv("EMA_WAV") or "ema.wav"

    tts = EMATTSService(device=os.getenv("EMA_DEVICE") or "auto", sample_rate=SAMPLE_RATE)
    collector = AudioCollector()
    worker = PipelineWorker(Pipeline([tts, collector]))
    await worker.queue_frames([TTSSpeakFrame(text), EndFrame()])
    await WorkerRunner(handle_sigint=False).run(worker)

    with wave.open(path, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(SAMPLE_RATE)
        out.writeframes(bytes(collector.audio))
    seconds = len(collector.audio) / 2 / SAMPLE_RATE
    print(f"Wrote {seconds:.1f} s of audio to {path}")


if __name__ == "__main__":
    asyncio.run(main())
