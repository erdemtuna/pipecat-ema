"""Process-wide EMA Lightning models and a cancellable PCM16 stream bridge.

Nothing here imports torch or ema-lightning until a model is first needed, so
importing ``pipecat_ema`` stays fast.
"""

import asyncio
import threading
from collections.abc import AsyncIterator, Callable
from typing import Any

from loguru import logger

EMA_SAMPLE_RATES = (48000, 24000, 16000, 8000)
"""Output sample rates EMA Lightning produces itself."""

EMA_NATIVE_SAMPLE_RATE = 48000
"""EMA Lightning's own sample rate, used when the pipeline asks for another one."""

_models: dict[str, Any] = {}
_models_lock = threading.Lock()


def resolve_device(device: str) -> str:
    """Resolve ``"auto"`` the way EMA Lightning does: CUDA when available, else CPU.

    Args:
        device: ``"auto"`` or a torch device string such as ``"cpu"`` or ``"cuda:0"``.

    Returns:
        A torch device string.
    """
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(device: str = "auto", *, lightning: bool = False) -> Any:
    """Return the process-wide EMA Lightning model for a device, loading it once.

    The first call for a device downloads the weights from Hugging Face if they
    are not cached and loads them; later calls return the same model. A failed
    load is not cached, so the next call tries again.

    Args:
        device: ``"auto"``, ``"cpu"``, ``"cuda"`` or ``"cuda:N"``.
        lightning: Compile the model and record CUDA graphs (``EMA.lightning()``).
            Only takes effect on a CUDA device.

    Returns:
        An ``ema_lightning.EMA`` instance.
    """
    key = resolve_device(device)
    with _models_lock:
        model = _models.get(key)
        if model is None:
            from ema_lightning import EMA

            logger.debug(f"Loading EMA Lightning on {key}")
            model = EMA(device=key)
            _models[key] = model
            logger.debug(f"Loaded EMA Lightning on {key}")
        if lightning and key.startswith("cuda"):
            model.lightning()
        return model


def pcm16(chunk: Any) -> bytes:
    """Convert a float32 mono chunk in [-1, 1] to little-endian 16-bit PCM.

    Samples are clipped first, so a full-scale +1.0 becomes 32767 instead of
    wrapping around to -32768.

    Args:
        chunk: A one-dimensional float32 numpy array.

    Returns:
        The PCM16 bytes.

    Raises:
        ValueError: If the chunk is not finite float32 mono audio.
    """
    import numpy as np

    if not isinstance(chunk, np.ndarray) or chunk.dtype != np.float32 or chunk.ndim != 1:
        raise ValueError("EMA Lightning did not return float32 mono audio")
    if not np.isfinite(chunk).all():
        raise ValueError("EMA Lightning returned non-finite samples")
    return np.rint(np.clip(chunk, -1.0, 1.0) * 32767).astype("<i2").tobytes()


class PCMStream:
    """Bridge one EMA Lightning ``Stream`` to asyncio as PCM16 chunks.

    Loading the model and waiting for each chunk run on worker threads, so the
    event loop never blocks. :meth:`cancel` calls EMA's ``Stream.cancel()``:
    EMA drops the rest of the text's work and wakes the thread waiting for the
    next chunk, so nothing keeps running for a cancelled stream. No chunk is
    delivered after cancellation.
    """

    def __init__(
        self,
        text: str,
        *,
        get_model: Callable[[], Any],
        sample_rate: int,
        speed: float,
        seed: int | None,
    ):
        """Prepare the stream; synthesis starts when :meth:`chunks` is iterated.

        Args:
            text: Text to synthesize. EMA Lightning normalizes it itself.
            get_model: Returns the EMA model. Called on a worker thread, so a
                slow first load does not block the event loop.
            sample_rate: One of :data:`EMA_SAMPLE_RATES`.
            speed: Speaking rate, from 0.25 to 4.
            seed: Seed for reproducible audio, or None for a random one.
        """
        self._text = text
        self._get_model = get_model
        self._sample_rate = sample_rate
        self._speed = speed
        self._seed = seed
        self._lock = threading.Lock()
        self._cancelled = False
        self._closed = False
        self._stream: Any = None

    @property
    def cancelled(self) -> bool:
        """Whether the stream was cancelled."""
        return self._cancelled

    def cancel(self):
        """Stop the stream. Safe to call from any thread, more than once."""
        self._cancelled = True
        self._close()

    def _close(self):
        with self._lock:
            self._closed = True
            stream = self._stream
        if stream is not None:
            stream.cancel()

    def _open(self) -> Any:
        model = self._get_model()
        stream = model.stream(
            self._text, speed=self._speed, seed=self._seed, sample_rate=self._sample_rate
        )
        with self._lock:
            if not self._closed:
                self._stream = stream
                return stream
        stream.cancel()
        return None

    def _next(self) -> bytes | None:
        try:
            chunk = next(self._stream)
        except StopIteration:
            return None
        return pcm16(chunk)

    async def chunks(self) -> AsyncIterator[bytes]:
        """Yield PCM16 chunks until EMA finishes, the stream is cancelled, or EMA fails.

        Raises:
            Exception: Whatever loading the model or synthesis raised.
        """
        try:
            if self._cancelled or await asyncio.to_thread(self._open) is None:
                return
            while not self._cancelled:
                audio = await asyncio.to_thread(self._next)
                if audio is None or self._cancelled:
                    return
                if audio:
                    yield audio
        finally:
            self._close()
