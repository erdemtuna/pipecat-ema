"""Tests for EMATTSService with a fake EMA model: no weights, no torch."""

import sys
import threading
import time
import types

import numpy as np
import pytest
from pipecat.frames.frames import (
    CancelFrame,
    ErrorFrame,
    InterruptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.tests.utils import SleepFrame, run_test

import pipecat_ema._model as ema_model
from pipecat_ema import EMATTSService, load_model
from pipecat_ema._model import pcm16

CHUNK_SAMPLES = 480


class FakeStream:
    """Stands in for ema_lightning.Stream: cancel() from any thread wakes a waiting reader."""

    def __init__(self, model, fail):
        self.model = model
        self.fail = fail
        self.sent = 0
        self.cancelled = threading.Event()
        self.over = False

    def __iter__(self):
        return self

    def __next__(self):
        if self.over or self.cancelled.is_set():
            raise StopIteration
        with self.model.lock:
            self.model.waiting += 1
        try:
            if self.fail:
                self.over = True
                raise RuntimeError("synthesis exploded")
            self.cancelled.wait(self.model.chunk_delay if self.sent else self.model.first_delay)
            if self.cancelled.is_set() or self.sent == self.model.chunks:
                self.over = True
                raise StopIteration
            self.sent += 1
            self.model.produced += 1
            return np.full(self.model.samples, 0.25, dtype=np.float32)
        finally:
            with self.model.lock:
                self.model.waiting -= 1

    def cancel(self):
        self.cancelled.set()

    close = cancel


class FakeEMA:
    """Stands in for ema_lightning.EMA: records calls and streams constant float32 chunks."""

    def __init__(self, chunks=3, first_delay=0.0, chunk_delay=0.0, fail_calls=(), samples=None):
        self.chunks = chunks
        self.samples = samples or CHUNK_SAMPLES
        self.first_delay = first_delay
        self.chunk_delay = chunk_delay
        self.fail_calls = set(fail_calls)
        self.calls: list[dict] = []
        self.streams: list[FakeStream] = []
        self.produced = 0
        self.waiting = 0
        self.lock = threading.Lock()

    def stream(self, text, speed=1.0, seed=None, sample_rate=48000):
        index = len(self.calls)
        self.calls.append({"text": text, "speed": speed, "seed": seed, "sample_rate": sample_rate})
        stream = FakeStream(self, fail=index in self.fail_calls)
        self.streams.append(stream)
        return stream

    def spoken_calls(self):
        return [c for c in self.calls if c["text"] != "Merhaba."]

    def wait_idle(self, timeout=2.0):
        """True once no thread is waiting for a chunk."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.waiting == 0:
                return True
            time.sleep(0.01)
        return False


def make_tts(model, **kwargs):
    kwargs.setdefault("warmup", False)
    kwargs.setdefault("sample_rate", 24000)
    return EMATTSService(model=model, **kwargs)


def audio_frames(frames):
    return [f for f in frames if isinstance(f, TTSAudioRawFrame)]


async def test_streams_pcm16_frames_at_the_requested_rate():
    model = FakeEMA(chunks=3)
    tts = make_tts(model, sample_rate=24000)

    down, _ = await run_test(tts, frames_to_send=[TTSSpeakFrame("Merhaba dünya.")])

    audio = audio_frames(down)
    assert audio
    assert {f.sample_rate for f in audio} == {24000}
    assert {f.num_channels for f in audio} == {1}
    assert sum(len(f.audio) for f in audio) == 3 * CHUNK_SAMPLES * 2
    assert model.calls == [
        {"text": "Merhaba dünya.", "speed": 1.0, "seed": None, "sample_rate": 24000}
    ]
    kinds = [type(f) for f in down if isinstance(f, (TTSStartedFrame, TTSStoppedFrame))]
    assert kinds == [TTSStartedFrame, TTSStoppedFrame]


async def test_rate_ema_cannot_produce_is_generated_at_48khz():
    model = FakeEMA(chunks=3, samples=4800)
    tts = make_tts(model, sample_rate=22050)

    down, _ = await run_test(tts, frames_to_send=[TTSSpeakFrame("Merhaba.")])

    assert model.calls[0]["sample_rate"] == 48000
    assert audio_frames(down)


async def test_text_reaches_ema_as_written():
    # EMA Lightning normalizes with normalizer-tr itself; the service must not.
    model = FakeEMA(chunks=1)
    tts = make_tts(model)

    await run_test(tts, frames_to_send=[TTSSpeakFrame("Bakiye 2.500 TL, %18 KDV dahil.")])

    assert model.calls[0]["text"] == "Bakiye 2.500 TL, %18 KDV dahil."


async def test_interruption_stops_synthesis_and_audio():
    model = FakeEMA(chunks=200, chunk_delay=0.02)
    tts = make_tts(model)

    down, _ = await run_test(
        tts,
        frames_to_send=[
            TTSSpeakFrame("Uzun bir cümle."),
            SleepFrame(sleep=0.6),
            InterruptionFrame(),
            SleepFrame(sleep=0.5),
        ],
    )

    (stream,) = model.streams
    assert stream.cancelled.is_set()
    assert 0 < model.produced < 200
    index = next(i for i, f in enumerate(down) if isinstance(f, InterruptionFrame))
    assert audio_frames(down[:index])
    assert not audio_frames(down[index:])
    assert tts._streams == {}
    assert model.wait_idle()


async def test_interruption_wakes_a_stream_waiting_for_its_next_chunk():
    # EMA Lightning 1.3's Stream.cancel() drops the work and wakes the thread
    # blocked on the next chunk, so the interruption does not wait for a slow
    # chunk to finish and no worker thread is left behind.
    model = FakeEMA(chunks=3, chunk_delay=60)
    tts = make_tts(model)

    start = time.monotonic()
    down, _ = await run_test(
        tts,
        frames_to_send=[
            TTSSpeakFrame("Uzun bir cümle."),
            SleepFrame(sleep=0.5),
            InterruptionFrame(),
            SleepFrame(sleep=0.2),
        ],
    )

    assert time.monotonic() - start < 10
    (stream,) = model.streams
    assert stream.cancelled.is_set()
    assert model.produced == 1
    assert model.wait_idle()
    index = next(i for i, f in enumerate(down) if isinstance(f, InterruptionFrame))
    assert sum(len(f.audio) for f in audio_frames(down[:index])) == CHUNK_SAMPLES * 2
    assert not audio_frames(down[index:])
    assert tts._streams == {}


async def test_cancel_frame_cancels_every_active_stream_and_the_warmup(fake_ema_module):
    tts = EMATTSService(device="cpu", sample_rate=24000)
    tts._get_model()
    (model,) = fake_ema_module
    model.chunks, model.chunk_delay = 3, 60

    start = time.monotonic()
    await run_test(
        tts,
        frames_to_send=[
            SleepFrame(sleep=0.3),
            TTSSpeakFrame("Birinci cümle."),
            SleepFrame(sleep=0.5),
            CancelFrame(),
        ],
        send_end_frame=False,
    )

    assert time.monotonic() - start < 10
    texts = [c["text"] for c in model.calls]
    assert texts == ["Merhaba.", "Birinci cümle."]
    assert all(s.cancelled.is_set() for s in model.streams)
    assert model.wait_idle()
    assert tts._streams == {}
    assert tts._warmup_stream is None


async def test_cold_start_longer_than_stop_timeout_keeps_one_audio_context():
    # Regression: Pipecat 1.12 ends an audio context after stop_frame_timeout_s
    # without frames, even while the model is still loading. The audio then
    # arrived after TTSStoppedFrame. The keepalive must hold the context open.
    model = FakeEMA(chunks=3, first_delay=1.0)
    tts = make_tts(model, stop_frame_timeout_s=0.2)

    down, _ = await run_test(tts, frames_to_send=[TTSSpeakFrame("Merhaba."), SleepFrame(sleep=0.5)])

    tts_frames = [
        f for f in down if isinstance(f, (TTSStartedFrame, TTSAudioRawFrame, TTSStoppedFrame))
    ]
    assert isinstance(tts_frames[0], TTSStartedFrame)
    assert isinstance(tts_frames[-1], TTSStoppedFrame)
    assert [type(f) for f in tts_frames].count(TTSStartedFrame) == 1
    assert [type(f) for f in tts_frames].count(TTSStoppedFrame) == 1
    assert sum(len(f.audio) for f in audio_frames(tts_frames)) == 3 * CHUNK_SAMPLES * 2


async def test_synthesis_error_is_reported_and_the_next_sentence_still_plays():
    model = FakeEMA(chunks=2, fail_calls={0})
    tts = make_tts(model)

    down, up = await run_test(
        tts,
        frames_to_send=[
            TTSSpeakFrame("Birinci."),
            SleepFrame(sleep=0.2),
            TTSSpeakFrame("İkinci."),
        ],
    )

    errors = [f for f in up if isinstance(f, ErrorFrame)]
    assert [e for e in errors if "synthesis exploded" in e.error]
    assert not any(e.fatal for e in errors)
    assert [c["text"] for c in model.calls] == ["Birinci.", "İkinci."]
    assert sum(len(f.audio) for f in audio_frames(down)) == 2 * CHUNK_SAMPLES * 2


@pytest.fixture
def fake_ema_module(monkeypatch):
    created = []

    class EMA(FakeEMA):
        def __init__(self, device="auto"):
            super().__init__(chunks=1)
            self.device = device
            self.lightning_calls = 0
            created.append(self)

        def lightning(self):
            self.lightning_calls += 1
            return self

    monkeypatch.setitem(sys.modules, "ema_lightning", types.SimpleNamespace(EMA=EMA))
    monkeypatch.setattr(ema_model, "_models", {})
    return created


def test_load_model_passes_the_device_and_shares_one_model(fake_ema_module):
    cpu = load_model("cpu")
    assert load_model("cpu") is cpu
    cuda = load_model("cuda:1", lightning=True)

    assert [m.device for m in fake_ema_module] == ["cpu", "cuda:1"]
    assert cuda.lightning_calls == 1
    assert cpu.lightning_calls == 0
    load_model("cpu", lightning=True)
    assert cpu.lightning_calls == 0


def test_load_failure_is_not_cached(monkeypatch):
    attempts = []

    class EMA:
        def __init__(self, device="auto"):
            attempts.append(device)
            if len(attempts) == 1:
                raise OSError("no network")

    monkeypatch.setitem(sys.modules, "ema_lightning", types.SimpleNamespace(EMA=EMA))
    monkeypatch.setattr(ema_model, "_models", {})

    with pytest.raises(OSError):
        load_model("cpu")
    assert isinstance(load_model("cpu"), EMA)
    assert attempts == ["cpu", "cpu"]


async def test_service_device_reaches_ema_and_warmup_runs_once(fake_ema_module):
    tts = EMATTSService(device="cpu", sample_rate=16000)

    await run_test(tts, frames_to_send=[SleepFrame(sleep=0.3), TTSSpeakFrame("Merhaba dünya.")])

    (model,) = fake_ema_module
    assert model.device == "cpu"
    warmups = [c for c in model.calls if c["text"] == "Merhaba."]
    assert warmups == [{"text": "Merhaba.", "speed": 1.0, "seed": 0, "sample_rate": 16000}]
    assert model.spoken_calls()[0]["text"] == "Merhaba dünya."


async def test_load_failure_reports_an_error_without_crashing(monkeypatch):
    class EMA:
        def __init__(self, device="auto"):
            raise OSError("weights unavailable")

    monkeypatch.setitem(sys.modules, "ema_lightning", types.SimpleNamespace(EMA=EMA))
    monkeypatch.setattr(ema_model, "_models", {})
    tts = EMATTSService(device="cpu", sample_rate=24000)

    _, up = await run_test(
        tts, frames_to_send=[SleepFrame(sleep=0.2), TTSSpeakFrame("Merhaba dünya.")]
    )

    errors = [f.error for f in up if isinstance(f, ErrorFrame)]
    assert any("failed to load" in e and "weights unavailable" in e for e in errors)
    assert any("synthesis failed" in e and "weights unavailable" in e for e in errors)


async def test_speed_and_seed_settings_reach_ema_and_can_change_at_runtime():
    model = FakeEMA(chunks=1)
    tts = make_tts(model, settings=EMATTSService.Settings(speed=1.2, seed=7))

    await run_test(
        tts,
        frames_to_send=[
            TTSSpeakFrame("Bir."),
            SleepFrame(sleep=0.1),
            TTSUpdateSettingsFrame(delta=EMATTSService.Settings(speed=0.8)),
            TTSSpeakFrame("İki."),
        ],
    )

    assert [(c["speed"], c["seed"]) for c in model.calls] == [(1.2, 7), (0.8, 7)]


@pytest.mark.parametrize(
    "settings",
    [{"speed": 0.1}, {"speed": 5}, {"speed": "fast"}, {"seed": -1}, {"seed": 1.5}],
)
def test_invalid_settings_are_rejected(settings):
    with pytest.raises(ValueError):
        EMATTSService(model=FakeEMA(), settings=EMATTSService.Settings(**settings))


def test_pcm16_saturates_instead_of_wrapping():
    chunk = np.array([1.0, 1.5, -1.0, -2.0, 0.0, 0.5], dtype=np.float32)
    samples = np.frombuffer(pcm16(chunk), dtype="<i2").tolist()
    assert samples == [32767, 32767, -32767, -32767, 0, 16384]


@pytest.mark.parametrize(
    "chunk",
    [
        np.zeros(4, dtype=np.float64),
        np.zeros((2, 2), dtype=np.float32),
        np.array([0.0, np.nan], dtype=np.float32),
    ],
)
def test_pcm16_rejects_unexpected_audio(chunk):
    with pytest.raises(ValueError):
        pcm16(chunk)
