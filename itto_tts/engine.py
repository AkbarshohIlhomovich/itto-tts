"""TTS: the native engine plus the generation loop. The model stays in memory; the audio decoder runs in its own thread,
next to the language model, so audio is ready almost as soon as its latents are."""
import ctypes as C
import json
import os
import queue
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np

from . import front, model

SAMPLE_RATE = 24000
VOICES = ("f1", "m1")
_FRAME = 1920      # samples per latent (80 ms)
_LATENT = 32
_LIB = Path(__file__).with_name("libitts.so")


def _ptr(a):
    return a.ctypes.data_as(C.c_void_p)


def _library():
    path = Path(os.environ.get("ITTO_TTS_LIB") or _LIB)
    if not path.is_file():
        raise RuntimeError(f"{path} not found: run scripts/build.sh first")
    lib = C.CDLL(str(path))
    if not lib.itts_cpu_ok():
        raise RuntimeError("itto-tts needs an x86-64 CPU with AVX2, FMA and F16C")
    for f in ("itts_open", "itts_state", "itts_mstate"):
        getattr(lib, f).restype = C.c_void_p
    return lib


def _check(code):
    if code != 0:
        raise RuntimeError(f"itto-tts engine error {code}")


class TTS:
    """tts = TTS(); tts.save("salom.wav", "Assalomu alaykum!"); for chunk in tts.stream("..."): play(chunk)

    Audio is float32, 24 kHz, mono. One object can be shared between threads: pieces of text take turns."""

    def __init__(self, model_dir=None, threads: int | None = None, voices=VOICES, cache_mb: int = 32):
        threads = threads or min(4, os.cpu_count() or 1)
        d = model.ensure(model_dir)
        from tokenizers import Tokenizer
        self._lib = _library()
        self._meta = json.loads((d / "bundle.json").read_text())
        self._tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self._h = C.c_void_p(self._lib.itts_open(str(d / "itts.bin").encode(), threads, threads))
        if not self._h.value:
            raise RuntimeError(f"{d / 'itts.bin'} is damaged: delete the folder and run again")
        self._voices = {}
        for v in voices:
            a = np.load(d / f"{v}.npy").astype(np.float32).reshape(-1, 1024)
            s = C.c_void_p(self._lib.itts_state(len(a)))
            _check(self._lib.itts_prefill(self._h, s, _ptr(a), len(a)))
            self._voices[v] = s
        self._lock = threading.Lock()          # the engine's scratch buffers are shared
        self._cache, self._cache_size, self._cache_cap = OrderedDict(), 0, cache_mb << 20
        self._cache_lock = threading.Lock()
        front.normalize("Soat 14:30 da 1 250 000 so'm.")   # the first call builds the tables

    # ---- public ----
    def speak(self, text, voice="f1", role="assistant", manner=None, pace=None, seed=0, pause=0.25, batch=4):
        """The whole audio at once. Pieces of a long text are generated together (`batch` at a time), which is faster
        than one by one. A repeated request comes from the cache."""
        key = (text, voice, role, manner, pace, seed, pause)
        with self._cache_lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key].astype(np.float32) / 32767
        group = self._pieces(text, voice, role, manner, pace)
        parts = [[] for _ in group]
        for o in range(0, len(group), batch):
            with self._lock:
                for i, a in self._generate(group[o:o + batch], voice, seed, False, 6):
                    if a is not None:
                        parts[o + i].append(a)
        gap, out = np.zeros(int(pause * SAMPLE_RATE), np.float32), []
        for i, p in enumerate(parts):
            out += ([gap] if i else []) + p
        audio = np.concatenate(out) if out else np.zeros(0, np.float32)
        self._remember(key, to_int16(audio))
        return audio

    def stream(self, text, voice="f1", role="assistant", manner=None, pace=None, seed=0, pause=0.25, chunk=3):
        """Chunks of audio as they are made: 80 ms first, growing to `chunk` x 80 ms. Stopping early (close the
        generator, or break out of the loop) stops the generation."""
        for i, piece in enumerate(self._pieces(text, voice, role, manner, pace)):
            if i:
                yield np.zeros(int(pause * SAMPLE_RATE), np.float32)
            with self._lock:
                for _, a in self._generate([piece], voice, seed, True, chunk):
                    if a is not None:
                        yield a

    def save(self, path, text, **kw):
        """Writes a file and returns its length in seconds; .wav directly, .mp3, .ogg (Opus), .m4a through ffmpeg."""
        from .audio import write
        audio = self.speak(text, **kw)
        write(path, to_int16(audio), SAMPLE_RATE)
        return len(audio) / SAMPLE_RATE

    def close(self):
        with self._lock:
            if self._h:
                for s in self._voices.values():
                    self._lib.itts_state_free(s)
                self._lib.itts_close(self._h)
                self._h, self._voices = None, {}

    # ---- inside ----
    def _remember(self, key, audio):
        if audio.nbytes > self._cache_cap:
            return
        with self._cache_lock:
            if key in self._cache:
                return
            self._cache[key] = audio
            self._cache_size += audio.nbytes
            while self._cache_size > self._cache_cap:
                self._cache_size -= self._cache.popitem(last=False)[1].nbytes

    def _pieces(self, text, voice, role, manner, pace):
        if voice not in self._voices:
            raise ValueError(f"voice {voice!r}: choose from {tuple(self._voices)}")
        tags = front.tags_for(role, manner, pace)
        return [(np.array(self._tok.encode(t).ids, np.int64), (3 if words <= 4 else 1) + 2)
                for t, words in front.pieces(text, role, tags)]

    def _max_frames(self, ids):
        m = self._meta
        return int((len(ids) / m["tokens_per_second_estimate"] + m["gen_seconds_padding"]) * m["frame_rate"])

    def _generate(self, group, voice, seed, quick, chunk):
        """Yields (i, audio) for the pieces of `group`, which run as one batch; (i, None) ends piece i."""
        lib, h, start, n = self._lib, self._h, self._voices[voice], len(group)
        if not h:
            raise RuntimeError("this TTS object is closed")
        lm_states, dec_states, threads = [], [], []
        latents, out, stop = queue.Queue(), queue.Queue(), threading.Event()

        def decoder():
            waiting = [[] for _ in range(n)]
            ended, closed, fresh = [False] * n, [False] * n, [True] * n
            need = [1 if quick else chunk] * n   # quick: 1, 1, 2, 3... frames, so playback never waits for the second chunk
            made = [0] * n
            fade = np.linspace(0, 1, self._meta["fade_in_samples"], dtype=np.float32)
            try:
                while not all(closed):
                    items = [latents.get()]
                    while not latents.empty():
                        items.append(latents.get())
                    for item in items:
                        if item is None:
                            return
                        i, x = item
                        if x is None:
                            ended[i] = True
                        else:
                            waiting[i].append(x)
                    for i in range(n):
                        while waiting[i] and (ended[i] or len(waiting[i]) >= need[i]):
                            k = min(len(waiting[i]), 24)
                            made[i] += k
                            need[i] = min(chunk, made[i]) if quick else chunk
                            z, audio = np.stack(waiting[i][:k]), np.empty(k * _FRAME, np.float32)
                            del waiting[i][:k]
                            _check(lib.itts_decode(h, dec_states[i], _ptr(z), k, _ptr(audio)))
                            if fresh[i]:
                                audio[:len(fade)] *= fade
                                fresh[i] = False
                            out.put((i, audio))
                        if ended[i] and not closed[i]:
                            closed[i] = True
                            out.put((i, None))
            except BaseException as ex:
                out.put(ex)

        def language_model():
            std = np.float32(np.sqrt(self._meta["temperature"]))
            try:
                active = []
                for i, (ids, after) in enumerate(group):
                    active.append({"i": i, "state": lm_states[i], "rng": np.random.default_rng(seed),
                                   "limit": self._max_frames(ids), "after": after, "eos": None})
                    _check(lib.itts_prefill_ids(h, lm_states[i], _ptr(ids), len(ids)))
                seq, step = np.full((n, _LATENT), np.nan, np.float32), 0
                while active and not stop.is_set():
                    b = len(active)
                    states = (C.c_void_p * b)(*[a["state"] for a in active])
                    noise = np.concatenate([(a["rng"].standard_normal((1, _LATENT)) * std).astype(np.float32) for a in active])
                    lat, eos = np.empty((b, _LATENT), np.float32), np.empty(b, np.float32)
                    _check(lib.itts_step(h, states, b, _ptr(seq), _ptr(noise), _ptr(lat), _ptr(eos), None))
                    keep = []
                    for j, a in enumerate(active):
                        if a["eos"] is None and eos[j] > self._meta["eos_threshold"] and step >= self._meta["min_frames_before_eos"]:
                            a["eos"] = step
                        if (a["eos"] is not None and step >= a["eos"] + a["after"]) or step >= a["limit"]:
                            latents.put((a["i"], None))
                        else:
                            latents.put((a["i"], lat[j]))
                            keep.append(j)
                    active, seq, step = [active[j] for j in keep], lat[keep].copy(), step + 1
                if stop.is_set():
                    latents.put(None)
            except BaseException as ex:
                latents.put(None)
                out.put(ex)

        try:
            for ids, _ in group:
                s = C.c_void_p(lib.itts_state(lib.itts_pos(start) + len(ids) + self._max_frames(ids) + 2))
                lib.itts_state_copy(s, start)
                lm_states.append(s)
                dec_states.append(C.c_void_p(lib.itts_mstate()))
            threads = [threading.Thread(target=f, daemon=True) for f in (language_model, decoder)]
            for t in threads:
                t.start()
            left = n
            while left:
                r = out.get()
                if isinstance(r, BaseException):
                    raise r
                left -= r[1] is None
                yield r
        finally:
            stop.set()
            for t in threads:
                t.join()
            for s in lm_states:
                lib.itts_state_free(s)
            for s in dec_states:
                lib.itts_mstate_free(s)


def to_int16(audio) -> np.ndarray:
    return (np.clip(audio, -1, 1) * 32767).astype(np.int16)
