"""Process-wide EMA Lightning models and a cancellable PCM16 stream bridge.

Nothing here imports torch or ema-lightning until a model is first needed, so
importing ``pipecat_ema`` stays fast.
"""

import asyncio
import threading
from collections.abc import AsyncIterator, Callable
from queue import Empty, Full, Queue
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
    """Run one ``EMA.stream()`` call on its own thread and hand PCM16 chunks to asyncio.

    The producer thread owns the EMA generator: a running ``next()`` cannot be
    interrupted, and a generator cannot be closed from another thread while it
    runs. Cancelling sets a flag; the producer closes the generator after the
    chunk in progress, which makes EMA drop the rest of that text's work. No
    chunk is delivered after cancellation. The queue holds at most two chunks,
    so a slow consumer slows synthesis down instead of buffering it.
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
            get_model: Returns the EMA model. Called on the producer thread, so a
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
        self._queue: Queue = Queue(maxsize=2)
        self._cancelled = threading.Event()
        self._thread = threading.Thread(target=self._produce, name="pipecat-ema", daemon=True)

    @property
    def cancelled(self) -> bool:
        """Whether the stream was cancelled."""
        return self._cancelled.is_set()

    def cancel(self):
        """Stop the stream. Safe to call from any thread, more than once."""
        self._cancelled.set()
        while True:
            try:
                self._queue.get_nowait()
            except Empty:
                return

    def _put(self, item: Any):
        while not self._cancelled.is_set():
            try:
                self._queue.put(item, timeout=0.05)
                return
            except Full:
                continue

    def _produce(self):
        iterator = None
        try:
            model = self._get_model()
            if self._cancelled.is_set():
                return
            iterator = iter(
                model.stream(
                    self._text,
                    speed=self._speed,
                    seed=self._seed,
                    sample_rate=self._sample_rate,
                )
            )
            for chunk in iterator:
                if self._cancelled.is_set():
                    break
                audio = pcm16(chunk)
                if audio:
                    self._put(audio)
        except Exception as error:
            self._put(error)
        finally:
            close = getattr(iterator, "close", None)
            if close is not None:
                try:
                    close()
                except Exception as error:
                    self._put(error)
            self._put(None)

    def _read(self) -> Any:
        try:
            return self._queue.get(timeout=0.1)
        except Empty:
            return b""

    async def chunks(self) -> AsyncIterator[bytes]:
        """Yield PCM16 chunks until EMA finishes, the stream is cancelled, or EMA fails.

        Raises:
            Exception: Whatever loading the model or synthesis raised.
        """
        self._thread.start()
        try:
            while not self._cancelled.is_set():
                item = await asyncio.to_thread(self._read)
                if self._cancelled.is_set() or item is None:
                    return
                if isinstance(item, BaseException):
                    raise item
                if item:
                    yield item
        finally:
            self.cancel()
