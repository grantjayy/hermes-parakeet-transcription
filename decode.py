"""Parakeet decoding with no Hermes imports.

Runs in-process inside the provider, or as a script under the interpreter
named by stt.parakeet.runtime_python.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from onnx_asr.adapters import TextResultsAsrAdapter

MODEL = "nemo-parakeet-tdt-0.6b-v2"
RATE = 16000
# onnx-asr documents 20–30 seconds for unsegmented model inputs. Disjoint
# 20-second windows bound encoder memory without repeating overlap tokens.
CHUNK_SAMPLES = 20 * RATE


class Decoder:
    def __init__(self) -> None:
        self._model: TextResultsAsrAdapter | None = None
        self._path: str | None = None
        self._lock = threading.Lock()

    def transcribe(self, file_path: str, model_path: object) -> tuple[str, int]:
        source = Path(file_path).expanduser().resolve(strict=True)
        if not source.is_file() or source.stat().st_size == 0:
            raise ValueError("Parakeet requires a nonempty audio file")
        try:
            import onnx_asr
            import numpy as np
            import soundfile as sf
        except ImportError as exc:
            raise RuntimeError(f"Parakeet dependency unavailable: {exc.name}; install plugin requirements") from exc
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("Parakeet dependency unavailable: ffmpeg")
        path = model_path
        if not isinstance(path, str) or not Path(path).expanduser().is_dir():
            raise ValueError("Parakeet requires stt.parakeet.model_path pointing to downloaded full model files")
        path = str(Path(path).expanduser().resolve())
        with tempfile.TemporaryDirectory(prefix="parakeet-") as temporary:
            normalized = Path(temporary) / "normalized.wav"
            result = subprocess.run([
                ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
                "-protocol_whitelist", "file,pipe", "-i", str(source),
                "-ac", "1", "-ar", str(RATE), "-sample_fmt", "s16", str(normalized),
            ], capture_output=True, check=False)
            if result.returncode:
                raise ValueError("Parakeet invalid or unsupported audio: ffmpeg normalization failed")
            pieces: list[str] = []
            with self._lock, sf.SoundFile(normalized) as audio:
                if len(audio) == 0:
                    raise ValueError("Parakeet audio contains no samples")
                if self._model is None or self._path != path:
                    self._model = onnx_asr.load_model(
                        MODEL, path=path, providers=["CPUExecutionProvider"],
                        preprocessor_config={"use_numpy_preprocessors": True},
                    )
                    self._path = path
                chunks = 0
                for samples in audio.blocks(blocksize=CHUNK_SAMPLES, dtype="float32"):
                    if not np.isfinite(samples).all():
                        raise ValueError("Parakeet audio contains nonfinite samples")
                    text = self._model.recognize(samples, sample_rate=RATE)
                    if not isinstance(text, str):
                        raise RuntimeError("Parakeet decoder returned invalid transcript")
                    pieces.append(text.strip())
                    chunks += 1
        return " ".join(part for part in pieces if part), chunks


def main() -> int:
    # The parent parses stdout as one JSON object, so everything else the
    # decoder and its native libraries print is sent to stderr.
    with os.fdopen(os.dup(1), "w") as reply:
        os.dup2(2, 1)
        try:
            request = json.load(sys.stdin)
            transcript, chunks = Decoder().transcribe(request["file_path"], request["model_path"])
            result: dict[str, str | int] = {"transcript": transcript, "chunks": chunks}
        except Exception as exc:
            result = {"error": str(exc)}
        json.dump(result, reply)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
