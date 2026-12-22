"""Model files: downloaded from Hugging Face once, repacked for the engine, kept in the cache folder."""
import os
import shutil
import sys
import tempfile
from pathlib import Path

REPO = "islomov/gapi-uz-gapiring-v2"
REVISION = "6d66dbee4024c3a04b0ef7c74f035ff06251d758"
GRAPHS = ("text_conditioner", "flow_lm_main", "flow_lm_flow", "mimi_decoder")
SMALL = ("bundle.json", "tokenizer.json", "voices/f1.npy", "voices/m1.npy")
FILES = ("itts.bin", "bundle.json", "tokenizer.json", "f1.npy", "m1.npy", "ATTRIBUTION.txt")
CREDIT = ("Gapiring by Gapi (https://gapi.uz), an adaptation of Kyutai Pocket TTS "
          "(https://huggingface.co/kyutai/pocket-tts), CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).\n"
          "Changes by itto-tts: the Gapiring Edge v2 weights were repacked into one file (itts.bin): int8 weights are "
          "reordered for AVX2, the text embedding is stored as float16, the constant time embedding is precomputed.\n")


def folder() -> Path:
    base = os.environ.get("ITTO_TTS_MODEL")
    return Path(base) if base else Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "itto-tts"


def ready(d: Path) -> bool:
    return all((d / f).is_file() for f in FILES)


def ensure(d: Path | None = None, quiet: bool = False) -> Path:
    """The folder with the packed model; downloads (~113 MB) and packs it when it is not there yet."""
    d = Path(d) if d else folder()
    if ready(d):
        return d
    from huggingface_hub import snapshot_download

    from .pack import pack
    if not quiet:
        print(f"itto-tts: downloading {REPO} (Edge v2, ~113 MB) to {d}", file=sys.stderr)
    d.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=d) as tmp:
        want = [f"edge/{g}_int8.onnx" for g in GRAPHS] + [f"edge/{f}" for f in SMALL]
        src = Path(snapshot_download(REPO, revision=REVISION, allow_patterns=want, local_dir=tmp)) / "edge"
        pack(src, Path(tmp) / "itts.bin")
        (Path(tmp) / "ATTRIBUTION.txt").write_text(CREDIT)
        for f in SMALL:
            shutil.copyfile(src / f, Path(tmp) / Path(f).name)
        for f in FILES:
            os.replace(Path(tmp) / f, d / f)
    return d
