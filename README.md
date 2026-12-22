# itto-tts

**English** | [O'zbekcha](README.uz.md)

Uzbek text-to-speech on a plain CPU: about 10× faster than real time, first sound in ~50 ms, ~215 MB of RAM. No GPU, no cloud.

> itto-tts is the voice of **ITTO**, a personal AI assistant on Telegram, and the counterpart of
> [itto-stt](https://github.com/AkbarshohIlhomovich/itto-stt) (speech-to-text).

```bash
itto-tts "Assalomu alaykum! Uchrashuv soat 14:30 da boshlanadi." -o salom.wav
```

**What is ours and what is not.** The model and the voices are
[Gapiring Edge v2](https://huggingface.co/islomov/gapi-uz-gapiring-v2) by [Gapi](https://gapi.uz), an adaptation of
[Kyutai Pocket TTS](https://huggingface.co/kyutai/pocket-tts). This project is a new engine for that model: ~900 lines of C
with AVX2 kernels that replace ONNX Runtime, and a small Python package around it.

Listen: [greeting, female](samples/salom-f1.mp3) · [numbers, male](samples/raqamlar-m1.mp3) · [story, male](samples/hikoya-m1.mp3)

## Speed

4 virtual cores of an Intel Broadwell server (AVX2, no AVX-512) that was also doing other work (load average 5–7).
Median of 5 runs, voice `f1`; the model is already in memory.

| Text | Audio | itto-tts, 4 threads | `gapiring` 0.2.1, 2 threads (its default) |
|---|---|---|---|
| short | 3.4 s | **0.41 s**, first sound 39 ms | 1.01 s, first sound 56 ms |
| with numbers | 7.8 s | **0.89 s**, first sound 74 ms | 2.65 s, first sound 119 ms |
| long | 11.8 s | **1.15 s**, first sound 50 ms | 3.59 s, first sound 77 ms |
| peak RAM | | **214 MB** | 306 MB |

On this machine the original was slower with 4 threads than with 2, so its better setting is shown. With 2 threads itto-tts
took 1.23 s for the long text, with 1 thread 2.14 s. Run it on yours: `python scripts/bench.py --compare`.

The voice is the same: the weights keep their int8 values. In a check with a speech recognizer, 31 of 40 clips came back
without an error, against 30 of 40 for the original; most misses were the recognizer writing number words as digits.

Where the speed comes from:

- int8 kernels written for this model's shapes, with weights laid out in the order they are read;
- the audio decoder runs in its own thread, in parallel with the language model;
- the sentences of a long text are generated together, as one batch;
- the state of each voice is computed once, at start.

## Install

Linux, x86-64 with AVX2, FMA and F16C (Intel since 2013, AMD since 2015), Python 3.10+, and a C compiler.

```bash
git clone https://github.com/AkbarshohIlhomovich/itto-tts
cd itto-tts
./scripts/build.sh                  # gcc or clang; without them: pip install ziglang, then run it again
pip install -e ".[ffmpeg]"          # [ffmpeg] pulls a static ffmpeg for .mp3/.ogg; skip it if ffmpeg is installed
```

The first run downloads the model from Hugging Face (~113 MB) and repacks it into `~/.cache/itto-tts`; after that no
network is needed. `ITTO_TTS_MODEL` moves that folder.

## Command line

```bash
itto-tts "Rahmat, salomat bo'ling." -o rahmat.ogg --voice m1
itto-tts -f hikoya.txt -o hikoya.mp3 --role narrator --manner tale
itto-tts "Salom!" -o - | aplay -f S16_LE -r 24000      # raw PCM while it is being generated
itto-tts --normalize "Narxi 1 250 000 so'm"           # Narxi bir million ikki yuz ellik ming so'm.
```

| Option | Meaning |
|---|---|
| `-o, --output` | `.wav`, `.mp3`, `.ogg`, `.m4a`, or `-` for a PCM stream (default `out.wav`) |
| `-f, --file` | read the text from a file |
| `--voice` | `f1` female (default), `m1` male |
| `--role`, `--manner` | the way of speaking, see below |
| `--pace` | `slow` or `fast` (with some manners) |
| `--seed N` | another reading of the same text |
| `--threads N` | CPU threads (default: up to 4) |
| `-v` | timing on stderr |

| Role | Manners |
|---|---|
| `assistant`, `assistant_formal` | `neutral` `warm` `cheerful` `empathetic` `calm` `dictation` `soothing` `serious` |
| `operator` | `neutral` `warm` `cheerful` `empathetic` `calm` `dictation` `persuasive` `brisk` `serious` |
| `narrator` | `book` `article` `news` `tale` |
| `emotional` | `angry` `upset` `irritated` `worried` `tired` `sceptical` `confused` `hurried` `joking` `grateful` `curious` `friendly` `calm` `elderly` |

## Python

```python
from itto_tts import TTS, to_int16

tts = TTS()                                             # ~1 s; keep one object and reuse it
tts.save("salom.wav", "Assalomu alaykum!", voice="f1", manner="warm")

audio = tts.speak("Bugun havo ochiq.", voice="m1")      # float32, 24 kHz, mono

for chunk in tts.stream("Eshitaman, bemalol gapiring."):  # 80 ms first, then up to 240 ms at a time
    play(to_int16(chunk).tobytes())
```

`speak` is the fast way to a file; `stream` is for live speech such as phone calls. One object can be shared between
threads. Numbers, dates, times, money and units are read out as words.

## How it works

```text
text -> normalizer (gapiring) -> tokens -> language model, one 80 ms latent per step -> flow -> decoder -> 24 kHz audio
        Python                             src/itts.c, thread pool 1                         src/itts.c, thread pool 2
```

```text
src/itts.c           the engine
itto_tts/engine.py   generation loop: batching, streaming, cache
itto_tts/pack.py     ONNX weights -> itts.bin
itto_tts/model.py    download on first use
scripts/build.sh     builds itto_tts/libitts.so
scripts/bench.py     the measurements above
tests/               pip install -e ".[test]" && pytest
```

Limits: x86-64 Linux only (no ARM, no Windows build), two voices, Edge v2 only (not Large v2).

## License and credits

Code: MIT, see [LICENSE](LICENSE). The model, the voices and the recordings in `samples/` are under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). If you share them, or audio made with them, give this credit:

> Gapiring by Gapi (https://gapi.uz), an adaptation of Kyutai Pocket TTS (https://huggingface.co/kyutai/pocket-tts), CC BY 4.0

Changes to the model files: repacked into one file for AVX2 (int8 values unchanged, text embedding stored as float16).
Text normalisation comes from the [gapiring](https://pypi.org/project/gapiring/) package (MIT). Details in [NOTICE](NOTICE).
