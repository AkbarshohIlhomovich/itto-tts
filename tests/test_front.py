import sys

import pytest

from itto_tts import front


def test_numbers_become_words():
    t = front.normalize("Uchrashuv soat 14:30 da, narxi 1 250 000 so'm.")
    assert not any(c.isdigit() for c in t)
    assert "bir million ikki yuz ellik ming so'm" in t


def test_onnxruntime_is_not_left_replaced():
    assert not isinstance(sys.modules.get("onnxruntime"), front._LazyORT)


def test_pieces():
    tags = front.tags_for("assistant", "warm")
    long = "Bugun havo yaxshi, kechqurun sayrga chiqamiz. " * 12
    out = front.pieces(long, "assistant", tags)
    assert len(out) > 3
    assert all(t.startswith(tags) and t[-1] in ".!?…" for t, _ in out)
    assert front.pieces("", "assistant", tags) == []


def test_unknown_manner():
    with pytest.raises(ValueError):
        front.tags_for("operator", "tale")
