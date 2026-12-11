"""English-only, full-precision Parakeet transcription through Hermes' native API."""
from __future__ import annotations

import json
import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from agent.transcription_provider import TranscriptionProvider

from .decode import MODEL, RATE, Decoder

if TYPE_CHECKING:
    from hermes_cli.plugins import PluginContext

logger = logging.getLogger(__name__)
# Hermes' default for a local STT child process: tools/transcription_command.py
# DEFAULT_COMMAND_STT_TIMEOUT_SECONDS.
RUNTIME_TIMEOUT_SECONDS = 300


def _decode_in_runtime(runtime: object, file_path: str, model_path: object) -> tuple[str, int]:
    if not isinstance(runtime, str) or not Path(runtime).is_absolute() or not Path(runtime).is_file():
        raise ValueError("Parakeet requires stt.parakeet.runtime_python as an absolute path to the plugin runtime interpreter")
    # A timed-out child is killed before it can remove its normalized audio, so
    # its temporary files live in a directory this process removes.
    with tempfile.TemporaryDirectory(prefix="parakeet-") as temporary:
        try:
            result = subprocess.run(
                [runtime, "-I", str(Path(__file__).with_name("decode.py"))],
                input=json.dumps({"file_path": file_path, "model_path": model_path}),
                capture_output=True, text=True, timeout=RUNTIME_TIMEOUT_SECONDS, check=False,
                env={**os.environ, "TMPDIR": temporary},
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"Parakeet runtime timed out after {RUNTIME_TIMEOUT_SECONDS}s") from exc
    if result.returncode:
        logger.error("Parakeet runtime stderr: %s", result.stderr)
        raise RuntimeError(f"Parakeet runtime exited with status {result.returncode}")
    try:
        reply: object = json.loads(result.stdout)
    except ValueError as exc:
        raise RuntimeError("Parakeet runtime returned an invalid result") from exc
    if not isinstance(reply, dict):
        raise RuntimeError("Parakeet runtime returned an invalid result")
    error, transcript, chunks = reply.get("error"), reply.get("transcript"), reply.get("chunks")
    if isinstance(error, str):
        raise RuntimeError(error)
    if not isinstance(transcript, str) or type(chunks) is not int:
        raise RuntimeError("Parakeet runtime returned an invalid result")
    return transcript, chunks


class ParakeetProvider(TranscriptionProvider):
    def __init__(self) -> None:
        self._decoder = Decoder()

    @property
    def name(self) -> str:
        return "parakeet"

    def list_models(self) -> list[dict[str, str | list[str]]]:
        return [{"id": MODEL, "display": "Parakeet TDT 0.6B v2 (full precision)", "languages": ["en"]}]

    def default_model(self) -> str:
        return MODEL

    def get_setup_schema(self) -> dict[str, str | list[dict[str, str]]]:
        return {"name": "NVIDIA Parakeet", "badge": "local", "tag": "English only; full precision CPU; requires ffmpeg and local model files", "env_vars": []}

    def transcribe(self, file_path: str, *, model: str | None = None,
                   language: str | None = None, **extra: object) -> dict[str, bool | str | dict[str, int | str]]:
        try:
            if model is not None and model != MODEL:
                raise ValueError(f"Parakeet requires model {MODEL!r}; got {model!r}")
            if language is not None and language.lower().split("-")[0] != "en":
                raise ValueError("Parakeet v2 supports English only (language en)")
            from hermes_cli.config import load_config
            config = load_config().get("stt", {}).get("parakeet", {})
            if config.get("quantization", "full") != "full":
                raise ValueError("Parakeet requires full precision")
            if config.get("execution_provider", "CPUExecutionProvider") != "CPUExecutionProvider":
                raise ValueError("Parakeet supports CPUExecutionProvider only")
            # Hermes' Python has no ONNX Runtime wheel on Intel macOS. See
            # docs/reference.md for the separate interpreter setup.
            runtime = config.get("runtime_python")
            if runtime is None:
                logger.info("Parakeet decoding in-process")
                transcript, chunks = self._decoder.transcribe(file_path, config.get("model_path"))
            else:
                logger.info("Parakeet decoding in runtime_python child process")
                transcript, chunks = _decode_in_runtime(runtime, file_path, config.get("model_path"))
            return {"success": True, "provider": self.name, "model": MODEL,
                    "transcript": transcript,
                    "metadata": {"chunks": chunks, "sample_rate": RATE,
                                 "quantization": "full", "execution_provider": "CPUExecutionProvider"}}
        except Exception as exc:
            logger.error("Parakeet transcription failed: %s", exc)
            return {"success": False, "provider": self.name, "transcript": "", "error": str(exc)}


def register(ctx: PluginContext) -> None:
    ctx.register_transcription_provider(ParakeetProvider())
