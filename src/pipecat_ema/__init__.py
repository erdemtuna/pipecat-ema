"""EMA Lightning Turkish text-to-speech for Pipecat."""

from pipecat_ema._model import load_model
from pipecat_ema.tts import EMATTSService, EMATTSSettings

__all__ = ["EMATTSService", "EMATTSSettings", "load_model"]
__version__ = "0.3.0"
