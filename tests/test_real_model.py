"""Opt-in smoke test with the real EMA Lightning model.

Skipped unless PIPECAT_EMA_REAL_MODEL=1. Downloads the weights from Hugging Face
on first use and runs on PIPECAT_EMA_DEVICE (default ``cpu``).
"""

import os
import time
import wave

import numpy as np
import pytest
from pipecat.frames.frames import ErrorFrame, InterruptionFrame, TTSAudioRawFrame, TTSSpeakFrame
from pipecat.tests.utils import SleepFrame, run_test

from pipecat_ema import EMATTSService, load_model

pytestmark = [
    pytest.mark.real_model,
    pytest.mark.skipif(
        os.environ.get("PIPECAT_EMA_REAL_MODEL") != "1",
        reason="set PIPECAT_EMA_REAL_MODEL=1 to run the real EMA Lightning model",
    ),
]

SAMPLE_RATE = 24000
TEXT = "Merhaba, bakiyeniz 2.500 TL. Son ödeme tarihi 05.03.2026."
LONG_TEXT = " ".join(
    [
        "Bugün hava çok güzel, yarın da yağmur yağacakmış; toplantı öğleden sonra başlayacak,",
        "herkesin raporlarını hazırlaması, sunumlarını gözden geçirmesi ve sorularını önceden",
        "göndermesi gerekiyor,",
    ]
    * 6
)


async def test_real_model_speaks_turkish_in_a_pipeline(tmp_path):
    device = os.environ.get("PIPECAT_EMA_DEVICE", "cpu")
    tts = EMATTSService(device=device, sample_rate=SAMPLE_RATE, warmup=False)

    start = time.perf_counter()
    down, up = await run_test(tts, frames_to_send=[TTSSpeakFrame(TEXT)])
    elapsed = time.perf_counter() - start

    assert not [f for f in up if isinstance(f, ErrorFrame)]
    audio = [f for f in down if isinstance(f, TTSAudioRawFrame)]
    assert audio
    assert {f.sample_rate for f in audio} == {SAMPLE_RATE}
    pcm = b"".join(f.audio for f in audio)
    samples = np.frombuffer(pcm, dtype="<i2")
    seconds = len(samples) / SAMPLE_RATE
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    assert seconds > 2.0
    assert rms > 100

    path = os.environ.get("PIPECAT_EMA_WAV") or str(tmp_path / "ema.wav")
    with wave.open(path, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(SAMPLE_RATE)
        out.writeframes(pcm)
    print(
        f"\nEMA Lightning on {device}: {seconds:.2f} s of audio in {len(audio)} frames, "
        f"rms {rms:.0f}, pipeline run {elapsed:.1f} s (includes model load), wav {path}"
    )


async def test_real_model_interruption_cancels_the_ema_stream():
    device = os.environ.get("PIPECAT_EMA_DEVICE", "cpu")
    model = load_model(device)
    streams = []

    class Recording:
        def stream(self, *args, **kwargs):
            stream = model.stream(*args, **kwargs)
            streams.append(stream)
            return stream

    full = model.say(LONG_TEXT, seed=0).duration
    tts = EMATTSService(
        model=Recording(),
        sample_rate=SAMPLE_RATE,
        warmup=False,
        settings=EMATTSService.Settings(seed=0),
    )

    start = time.perf_counter()
    down, up = await run_test(
        tts,
        frames_to_send=[
            TTSSpeakFrame(LONG_TEXT),
            SleepFrame(sleep=1.5),
            InterruptionFrame(),
            SleepFrame(sleep=0.5),
        ],
    )
    elapsed = time.perf_counter() - start

    assert not [f for f in up if isinstance(f, ErrorFrame)]
    (stream,) = streams
    assert list(stream) == []
    index = next(i for i, f in enumerate(down) if isinstance(f, InterruptionFrame))
    before = sum(len(f.audio) for f in down[:index] if isinstance(f, TTSAudioRawFrame))
    assert not [f for f in down[index:] if isinstance(f, TTSAudioRawFrame)]
    seconds = before / 2 / SAMPLE_RATE
    assert 0 < seconds < full / 2
    print(
        f"\nEMA Lightning on {device}: {seconds:.2f} of {full:.2f} s of audio before the "
        f"interruption, pipeline run {elapsed:.1f} s"
    )
