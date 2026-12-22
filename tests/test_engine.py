import threading
import wave

import numpy as np
import pytest

from itto_tts import TTS, model
from itto_tts.cli import main

if not model.ready(model.folder()):
    pytest.skip("model not downloaded: run itto-tts once, or set ITTO_TTS_MODEL", allow_module_level=True)

TEXT = "Assalomu alaykum! Uchrashuv ertaga soat 14:30 da boshlanadi. Kechikmang, iltimos."


@pytest.fixture(scope="module")
def tts():
    t = TTS()
    yield t
    t.close()


@pytest.mark.parametrize("voice", ["f1", "m1"])
def test_speak(tts, voice):
    a = tts.speak(TEXT, voice)
    assert a.dtype == np.float32 and np.isfinite(a).all()
    assert 4 < len(a) / 24000 < 12
    assert 0.05 < np.abs(a).max() <= 1.5


def test_stream_equals_file(tts):
    whole, chunks = tts.speak(TEXT, "m1", seed=3), list(tts.stream(TEXT, "m1", seed=3))
    assert len(chunks[0]) == 1920
    joined = np.concatenate(chunks)
    assert len(joined) == len(whole) and np.abs(joined - whole).max() < 1e-4


def test_batch_does_not_change_audio(tts):
    text = "Bugun havo yaxshi, kechqurun sayrga chiqamiz. Ertaga esa yomg'ir yog'ishi mumkin. " * 4
    a, b = tts.speak(text, seed=1, batch=4), tts.speak(text, seed=1, pause=0.2500001, batch=1)
    assert len(a) == len(b) and np.abs(a - b).max() < 1e-3


def test_stop_early_then_speak(tts):
    g = tts.stream(TEXT)
    next(g)
    g.close()
    assert len(tts.speak("Rahmat, salomat bo'ling.")) > 24000


def test_threads(tts):
    want = [tts.speak(TEXT, seed=s) for s in range(3)]
    tts._cache.clear()
    tts._cache_size = 0
    got = {}
    ts = [threading.Thread(target=lambda s=s: got.__setitem__(s, tts.speak(TEXT, seed=s))) for s in range(3)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert all(np.abs(got[s] - want[s]).max() < 1e-3 for s in range(3))


def test_empty_and_bad_input(tts):
    assert len(tts.speak("")) == 0
    with pytest.raises(ValueError):
        tts.speak("Salom", "x9")


def test_cli(tmp_path):
    out = tmp_path / "a.wav"
    main(["Assalomu alaykum.", "-o", str(out)])
    with wave.open(str(out)) as w:
        assert w.getframerate() == 24000 and w.getnframes() > 12000
