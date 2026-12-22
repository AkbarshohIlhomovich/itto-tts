"""itto-tts: fast Uzbek text-to-speech on a CPU. A native AVX2 engine for the Gapiring Edge v2 model.

    from itto_tts import TTS
    tts = TTS()
    tts.save("salom.wav", "Assalomu alaykum! Uchrashuv soat 14:30 da boshlanadi.", voice="f1", manner="warm")
"""
from .engine import SAMPLE_RATE, TTS, VOICES, to_int16
from .front import PACES, ROLE_MANNERS, normalize

__version__ = "0.1.0"
__all__ = ["TTS", "VOICES", "ROLE_MANNERS", "PACES", "SAMPLE_RATE", "normalize", "to_int16"]
