"""EMA Lightning text-to-speech service for Pipecat."""

import asyncio
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any

from loguru import logger
from pipecat.frames.frames import CancelFrame, EndFrame, ErrorFrame, Frame, StartFrame
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TextAggregationMode, TTSService
from pipecat.transcriptions.language import Language
from pipecat.utils.tracing.service_decorators import traced_tts
from pipecat.utils.types import NOT_GIVEN, NotGiven, is_given

from pipecat_ema._model import (
    EMA_NATIVE_SAMPLE_RATE,
    EMA_SAMPLE_RATES,
    PCMStream,
    load_model,
)

WARMUP_TEXT = "Merhaba."


@dataclass
class EMATTSSettings(TTSSettings):
    """Settings for EMATTSService.

    Parameters:
        speed: Speaking rate, from 0.25 to 4. Defaults to 1.0.
        seed: Seed for reproducible audio. None (the default) picks a random
            seed for each sentence.
    """

    speed: float | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    seed: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


def _check_speed(speed: Any):
    if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not 0.25 <= speed <= 4:
        raise ValueError("EMA Lightning speed must be a number from 0.25 to 4")


def _check_seed(seed: Any):
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or seed < 0):
        raise ValueError("EMA Lightning seed must be None or a non-negative integer")


class EMATTSService(TTSService):
    """Turkish text-to-speech with EMA Lightning, running locally on CPU or GPU.

    EMA Lightning is a small Turkish TTS model. It reads numbers, dates, money,
    units and abbreviations aloud itself, through normalizer-tr, so the text is
    passed to it as the LLM wrote it.

    The model is loaded once per device and process and shared by every
    service instance. Loading happens in the background when the pipeline
    starts (``warmup=True``) or on the first sentence, and never blocks the
    event loop. Each sentence is streamed as 16-bit PCM while it is
    synthesized. An interruption cancels the sentence's EMA Lightning stream:
    EMA drops the rest of its work at once and no more audio is sent.
    """

    Settings = EMATTSSettings
    _settings: Settings

    def __init__(
        self,
        *,
        device: str = "auto",
        lightning: bool = False,
        warmup: bool = True,
        model: Any | None = None,
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the EMA Lightning TTS service.

        Args:
            device: Where the model runs: ``"auto"`` (CUDA when available,
                otherwise CPU), ``"cpu"``, ``"cuda"`` or ``"cuda:N"``.
            lightning: On a CUDA device, compile the model and record CUDA graphs
                with ``EMA.lightning()`` when it loads. Takes longer to load and
                makes synthesis faster. Ignored on CPU.
            warmup: Load the model and synthesize a short phrase in the
                background when the pipeline starts, so the first reply does not
                wait for the model.
            model: An already loaded ``ema_lightning.EMA`` to use instead of the
                shared one. ``device`` and ``lightning`` are then ignored.
            settings: Runtime-updatable settings. Defaults to speed 1.0, a random
                seed per sentence and Turkish.
            **kwargs: Additional arguments passed to the parent `TTSService`,
                such as ``sample_rate`` or ``text_transforms``.

        Raises:
            ValueError: If ``speed`` or ``seed`` in ``settings`` is out of range.
        """
        default_settings = self.Settings(
            model="ema-lightning",
            voice=None,
            language=Language.TR,
            speed=1.0,
            seed=None,
        )
        if settings is not None:
            default_settings.apply_update(settings)
        _check_speed(default_settings.speed)
        _check_seed(default_settings.seed)

        kwargs.setdefault("text_aggregation_mode", TextAggregationMode.SENTENCE)
        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            settings=default_settings,
            **kwargs,
        )

        self._device = device
        self._lightning = lightning
        self._warmup = warmup
        self._model = model
        self._streams: dict[str, set[PCMStream]] = {}
        self._warmup_task: asyncio.Task | None = None
        self._warmup_stream: PCMStream | None = None

    def can_generate_metrics(self) -> bool:
        """Indicate that this service supports TTFB and usage metrics.

        Returns:
            True.
        """
        return True

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        return load_model(self._device, lightning=self._lightning)

    async def start(self, frame: StartFrame):
        """Start the service and, with ``warmup=True``, prepare the model in the background.

        Args:
            frame: The start frame.
        """
        await super().start(frame)
        if self._warmup and self._warmup_task is None:
            self._warmup_task = self.create_task(self._run_warmup(), name="ema-warmup")

    async def stop(self, frame: EndFrame):
        """Stop the service and any synthesis in progress.

        Args:
            frame: The end frame.
        """
        await self._stop_all()
        await super().stop(frame)

    async def cancel(self, frame: CancelFrame):
        """Cancel the service and any synthesis in progress.

        Args:
            frame: The cancel frame.
        """
        await self._stop_all()
        await super().cancel(frame)

    async def cleanup(self):
        """Release the service's resources."""
        await self._stop_all()
        await super().cleanup()

    async def on_audio_context_interrupted(self, context_id: str):
        """Stop synthesizing the interrupted context.

        Args:
            context_id: The audio context that was interrupted.
        """
        for stream in self._streams.pop(context_id, set()):
            stream.cancel()
        await super().on_audio_context_interrupted(context_id)

    async def _stop_all(self):
        for streams in self._streams.values():
            for stream in streams:
                stream.cancel()
        self._streams.clear()
        if self._warmup_stream is not None:
            self._warmup_stream.cancel()
        if self._warmup_task is not None:
            await self.cancel_task(self._warmup_task)
            self._warmup_task = None

    async def _run_warmup(self):
        """Load the model and synthesize a short phrase once."""
        stream = PCMStream(
            WARMUP_TEXT,
            get_model=self._get_model,
            sample_rate=self._ema_sample_rate(),
            speed=1.0,
            seed=0,
        )
        self._warmup_stream = stream
        try:
            async for _ in stream.chunks():
                pass
            if not stream.cancelled:
                logger.debug(f"{self}: EMA Lightning is ready")
        except Exception as e:
            await self.push_error(error_msg=f"EMA Lightning failed to load: {e}", exception=e)
        finally:
            stream.cancel()
            if self._warmup_stream is stream:
                self._warmup_stream = None

    def _ema_sample_rate(self) -> int:
        rate = self.sample_rate
        return rate if rate in EMA_SAMPLE_RATES else EMA_NATIVE_SAMPLE_RATE

    async def _keep_context_alive(self, context_id: str):
        # Pipecat 1.12-1.17 ends an audio context that receives nothing for
        # stop_frame_timeout_s, even while run_tts is still waiting for a model
        # that is loading or synthesizing a long first chunk. The audio that
        # follows would then be cut off from its TTSStartedFrame.
        interval = min(1.0, self._stop_frame_timeout_s / 3)
        while True:
            self._refresh_audio_context(context_id)
            await asyncio.sleep(interval)

    async def _update_settings(self, delta: Settings) -> dict[str, Any]:
        """Apply a settings delta.

        Speed and seed changes take effect from the next sentence. Model, voice
        and language changes are stored but have no effect: EMA Lightning has
        one Turkish voice.

        Args:
            delta: The settings to change.

        Returns:
            The settings that changed.
        """
        if is_given(delta.speed):
            _check_speed(delta.speed)
        if is_given(delta.seed):
            _check_seed(delta.seed)
        changed = await super()._update_settings(delta)
        unhandled = {k: v for k, v in changed.items() if k not in ("speed", "seed")}
        if unhandled:
            self._warn_unhandled_updated_settings(unhandled)
        return changed

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        """Synthesize one sentence with EMA Lightning and stream it as PCM16.

        Args:
            text: The text to speak, as written; EMA Lightning normalizes it.
            context_id: The audio context the frames belong to.

        Yields:
            Frame: Audio frames, or an ErrorFrame if synthesis fails.
        """
        sample_rate = self._ema_sample_rate()
        stream = PCMStream(
            text,
            get_model=self._get_model,
            sample_rate=sample_rate,
            speed=self._settings.speed,
            seed=self._settings.seed,
        )
        self._streams.setdefault(context_id, set()).add(stream)
        keepalive = self.create_task(self._keep_context_alive(context_id), name="ema-keepalive")
        try:
            await self.start_tts_usage_metrics(text)
            async for frame in self._stream_audio_frames_from_iterator(
                stream.chunks(), in_sample_rate=sample_rate, context_id=context_id
            ):
                if stream.cancelled:
                    return
                await self.stop_ttfb_metrics()
                yield frame
        except Exception as e:
            logger.error(f"{self} synthesis error: {e}")
            yield ErrorFrame(error=f"EMA Lightning synthesis failed: {e}")
        finally:
            await self.cancel_task(keepalive)
            stream.cancel()
            streams = self._streams.get(context_id)
            if streams is not None:
                streams.discard(stream)
                if not streams:
                    del self._streams[context_id]
            await self.stop_ttfb_metrics()
