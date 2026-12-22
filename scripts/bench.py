"""Speed of itto-tts, and of the original `gapiring` package on the same texts (--compare; needs onnxruntime).

    python scripts/bench.py [--threads 4] [--runs 5] [--compare]
"""
import argparse
import os
import statistics as st
import subprocess
import sys
import time

TEXTS = {
    "short": "Assalomu alaykum, sizga qanday yordam bera olaman?",
    "numbers": "Uchrashuv 25-dekabr soat 14:30 da, narxi 1 250 000 so'm, chegirma 15 foiz.",
    "long": "Assalomu alaykum! Bugun havo ochiq, uchrashuvlaringiz tartibda, muhim xabarlarni ham ko'rib chiqdim. Kechqurun "
            "sizga qisqa hisobot tayyorlab beraman, shu orada savolingiz bo'lsa, bemalol yozavering.",
}


def rss():
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) // 1024 for line in f if line.startswith("VmHWM"))


def run(name, runs, speak, stream):
    for key, text in TEXTS.items():
        whole, first = [], []
        for seed in range(runs):
            t = time.perf_counter()
            n = speak(text, seed)
            whole.append(time.perf_counter() - t)
            t = time.perf_counter()
            g = stream(text, seed)
            next(g)
            first.append(time.perf_counter() - t)
            g.close()
        w = st.median(whole)
        print(f"{name:9} {key:8} audio {n / 24000:5.1f} s | file {w:5.2f} s, {n / 24000 / w:4.1f}x real time | "
              f"first audio {st.median(first) * 1000:4.0f} ms", flush=True)
    print(f"{name:9} peak RAM {rss()} MB, load average {os.getloadavg()[0]:.1f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--threads", type=int, default=min(4, os.cpu_count()))
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--compare", action="store_true")
    p.add_argument("--original-threads", type=int, default=2, help="threads for the original (2 is its default)")
    p.add_argument("--original", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.original:
        import numpy as np
        from gapiring import Gapiring
        g = Gapiring("edge", threads=a.threads)
        g.speak("Salom.", "f1")
        run("gapiring", a.runs, lambda t, s: len(np.asarray(g.speak(t, "f1", "assistant", "warm", seed=s))),
            lambda t, s: iter(g.stream(t, "f1", "assistant", "warm", seed=s)))
        return
    from itto_tts import TTS
    tts = TTS(threads=a.threads)
    tts.speak("Salom.")
    run("itto-tts", a.runs, lambda t, s: len(tts.speak(t, "f1", "assistant", "warm", seed=s)),
        lambda t, s: tts.stream(t, "f1", "assistant", "warm", seed=s))
    if a.compare:
        subprocess.run([sys.executable, __file__, "--original", "--threads", str(a.original_threads), "--runs", str(a.runs)], check=True)


if __name__ == "__main__":
    main()
