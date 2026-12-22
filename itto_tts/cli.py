import argparse
import sys
import time


def main(argv=None):
    from . import PACES, ROLE_MANNERS, TTS, VOICES, __version__, normalize, to_int16

    p = argparse.ArgumentParser(prog="itto-tts", description="Uzbek text-to-speech on a CPU.")
    p.add_argument("text", nargs="?", help="what to say; - or nothing reads standard input")
    p.add_argument("-f", "--file", help="read the text from a file")
    p.add_argument("-o", "--output", default="out.wav", help=".wav, .mp3, .ogg, .m4a; - writes raw 24 kHz s16le PCM to stdout "
                   "as it is generated (default: out.wav)")
    p.add_argument("--voice", default="f1", choices=VOICES, help="f1 female, m1 male (default: f1)")
    p.add_argument("--role", default="assistant", choices=sorted(ROLE_MANNERS))
    p.add_argument("--manner", choices=sorted({m for ms in ROLE_MANNERS.values() for m in ms}))
    p.add_argument("--pace", choices=PACES)
    p.add_argument("--seed", type=int, default=0, help="another number gives another reading of the same text")
    p.add_argument("--threads", type=int, help="CPU threads (default: up to 4)")
    p.add_argument("--model", help="folder of the packed model (default: ~/.cache/itto-tts)")
    p.add_argument("--normalize", action="store_true", help="only print the text as it will be read")
    p.add_argument("-v", "--verbose", action="store_true", help="timing on stderr")
    p.add_argument("--version", action="version", version=__version__)
    a = p.parse_args(argv)
    if a.file:
        with open(a.file, encoding="utf-8") as f:
            text = f.read()
    else:
        text = sys.stdin.read() if a.text in (None, "-") else a.text
    if not text.strip():
        p.error("no text")
    if a.normalize:
        print(normalize(text))
        return
    kw = {"voice": a.voice, "role": a.role, "manner": a.manner, "pace": a.pace, "seed": a.seed}
    try:
        t0 = time.perf_counter()
        tts = TTS(a.model, a.threads)
        t1 = time.perf_counter()
        if a.output == "-":
            for chunk in tts.stream(text, **kw):
                sys.stdout.buffer.write(to_int16(chunk).tobytes())
                sys.stdout.buffer.flush()
            return
        seconds = tts.save(a.output, text, **kw)
    except (ValueError, RuntimeError, OSError) as ex:
        sys.exit(f"itto-tts: {ex}")
    if a.verbose:
        t = time.perf_counter() - t1
        print(f"model {t1 - t0:.2f} s, {seconds:.1f} s of audio in {t:.2f} s ({seconds / t:.1f}x real time)", file=sys.stderr)
