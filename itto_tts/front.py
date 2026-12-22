"""Text front end: the `gapiring` package turns numbers, dates, money and units into Uzbek words and splits long text.

`gapiring` imports onnxruntime at module level, which costs ~60 MB of RAM and is not needed here. While it is being
imported, a proxy stands in for onnxruntime; the proxy loads the real module if anyone actually uses it.
"""
import importlib
import sys
import types


class _LazyORT(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        if sys.modules.get("onnxruntime") is self:
            del sys.modules["onnxruntime"]
        return getattr(importlib.import_module("onnxruntime"), name)


def _load():
    proxy = None
    if "onnxruntime" not in sys.modules:
        proxy = sys.modules["onnxruntime"] = _LazyORT("onnxruntime")
    try:
        from gapiring import engine, text_front
    finally:
        if proxy is not None and sys.modules.get("onnxruntime") is proxy:
            del sys.modules["onnxruntime"]
    return engine, text_front


_engine, _text = _load()
ROLE_MANNERS = _engine.ROLE_MANNERS
PACES = tuple(_engine.PACES)
tags_for = _engine.tags_for


def normalize(text: str) -> str:
    """'Soat 14:30 da' -> 'Soat o'n to'rt yarimda' and so on; words are left as written."""
    return _text.prepare(text, register="literary")


def pieces(text: str, role: str, tags: str, normalized: bool = False) -> list[str]:
    """Model-ready pieces (a sentence or two each) with the role and manner symbols in front."""
    out = []
    for p in _engine.split_text(text if normalized else normalize(text), *_engine.PIECE.get(role, ())):
        t = _engine.pocket_text(p, tags)
        if len(t) == len(tags):
            continue
        out.append((t + ("" if t[-1] in ".!?…" else "."), len(p.split())))
    return out
