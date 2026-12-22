"""Writing audio files: WAV with the standard library, everything else through ffmpeg."""
import shutil
import subprocess
import wave
from pathlib import Path

_CODEC = {".ogg": ["-c:a", "libopus", "-b:a", "48k"], ".opus": ["-c:a", "libopus", "-b:a", "48k"],
          ".mp3": ["-c:a", "libmp3lame", "-b:a", "96k"], ".m4a": ["-c:a", "aac", "-b:a", "96k"]}


def ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise RuntimeError('ffmpeg not found: install it, or run pip install "itto-tts[ffmpeg]"') from None


def write(path, pcm, rate: int):
    """pcm: int16, mono."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".wav":
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(pcm.tobytes())
        return
    if ext not in _CODEC:
        raise ValueError(f"{path.name}: use .wav, {', '.join(_CODEC)}")
    r = subprocess.run([ffmpeg(), "-loglevel", "error", "-y", "-f", "s16le", "-ar", str(rate), "-ac", "1", "-i", "pipe:0",
                        *_CODEC[ext], str(path)], input=pcm.tobytes(), capture_output=True)
    if r.returncode:
        raise RuntimeError("ffmpeg: " + r.stderr.decode(errors="ignore")[-300:])
