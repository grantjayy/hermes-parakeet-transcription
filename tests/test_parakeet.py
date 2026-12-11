# FORK-FILE parakeet
"""External Parakeet must be discovered and selected by the native STT consumer."""
from pathlib import Path
import os
import shutil

import pytest
import yaml

try:
    from speech.transcription.transcriber import transcribe_audio
except ModuleNotFoundError as exc:
    if exc.name != "speech":
        raise
    # Older Hermes hosts keep the transcription entry point under tools.
    from tools.transcription_tools import transcribe_audio

FILES = ("__init__.py", "decode.py", "plugin.yaml", "requirements.txt", "README.md")


def test_real_short_and_multichunk(tmp_path):
    import json
    import re

    resources = _stage({})
    results = [transcribe_audio(str(resources / name)) for name in
               ("speech-0.wav", "speech-1.wav", "multi.wav")]
    Path(os.environ["PARAKEET_TEST_RECEIPT"]).write_text(json.dumps(results, indent=2))
    assert all(result["success"] for result in results), results
    first, second, multi = results
    assert first["provider"] == "parakeet"
    assert first["model"] == "nemo-parakeet-tdt-0.6b-v2"
    assert first["metadata"]["quantization"] == "full"
    assert first["metadata"]["execution_provider"] == "CPUExecutionProvider"
    assert "apostle of the middle classes" in first["transcript"].lower()
    assert "less interesting than his" in second["transcript"].lower()
    assert multi["metadata"]["chunks"] == 2
    def words(text):
        return re.findall(r"[a-z]+", text.lower())
    assert words(multi["transcript"]) == words(first["transcript"]) + words(second["transcript"])
    invalid = tmp_path / "invalid.wav"
    invalid.write_bytes(b"not audio")
    failure = transcribe_audio(str(invalid))
    assert not failure["success"] and "invalid or unsupported audio" in failure["error"]


def _stage(parakeet):
    from hermes_cli.plugins import discover_plugins

    source = Path(__file__).resolve().parent.parent
    resources = Path(os.environ["PARAKEET_TEST_RESOURCES"])
    home = Path(os.environ["HERMES_HOME"])
    target = home / "plugins/hermes-parakeet-transcription"
    target.mkdir(parents=True)
    for name in FILES:
        shutil.copyfile(source / name, target / name)
    (home / "config.yaml").write_text(yaml.safe_dump({
        "plugins": {"enabled": ["hermes-parakeet-transcription"]},
        "stt": {"provider": "parakeet", "parakeet": {
            "model_path": str(resources / "model"), **parakeet,
        }},
    }))
    discover_plugins(force=True)
    return resources


def test_runtime_python_decodes_without_host_decoder(tmp_path, monkeypatch, parakeet_runtime_python):
    import json
    import re
    import sys
    import time

    resources = _stage({"runtime_python": str(parakeet_runtime_python)})
    # Hermes' own interpreter has no decoder packages on Intel macOS.
    monkeypatch.setitem(sys.modules, "onnx_asr", None)
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    results, seconds = [], []
    for name in ("speech-0.wav", "speech-1.wav", "multi.wav"):
        started = time.perf_counter()
        results.append(transcribe_audio(str(resources / name)))
        seconds.append(round(time.perf_counter() - started, 2))
    receipt = Path(os.environ["PARAKEET_TEST_RECEIPT"]).with_suffix(".runtime.json")
    receipt.write_text(json.dumps({"results": results, "seconds": seconds}, indent=2))
    assert all(result["success"] for result in results), results
    first, second, multi = results
    assert "apostle of the middle classes" in first["transcript"].lower()
    assert "less interesting than his" in second["transcript"].lower()
    assert multi["metadata"]["chunks"] == 2
    def words(text):
        return re.findall(r"[a-z]+", text.lower())
    assert words(multi["transcript"]) == words(first["transcript"]) + words(second["transcript"])
    invalid = tmp_path / "invalid.wav"
    invalid.write_bytes(b"not audio")
    failure = transcribe_audio(str(invalid))
    assert not failure["success"] and "invalid or unsupported audio" in failure["error"]


def test_missing_model_path_reports_setup_error():
    resources = _stage({"model_path": None})
    result = transcribe_audio(str(resources / "speech-0.wav"))
    assert not result["success"], result
    assert result["provider"] == "parakeet"
    assert "stt.parakeet.model_path" in result["error"]


@pytest.mark.parametrize("runtime", ["absent/python", "python3"], ids=["absent", "relative"])
def test_runtime_python_must_be_an_absolute_file(tmp_path, runtime):

    if runtime.startswith("absent"):
        runtime = str(tmp_path / runtime)
    resources = _stage({"runtime_python": runtime})
    result = transcribe_audio(str(resources / "speech-0.wav"))
    assert not result["success"] and "runtime_python" in result["error"], result


@pytest.mark.parametrize(("script", "error"), [
    ("echo not-json", "Parakeet runtime returned an invalid result"),
    ("echo '{\"transcript\": 1}'", "Parakeet runtime returned an invalid result"),
    ("echo boom >&2; exit 3", "Parakeet runtime exited with status 3"),
    ("exec /bin/sleep 30", "Parakeet runtime timed out after 1s"),
], ids=["malformed", "wrong-shape", "nonzero", "timeout"])
def test_runtime_failures_are_reported(tmp_path, monkeypatch, script, error):
    import sys

    runtime = tmp_path / "runtime"
    runtime.write_text(f"#!/bin/sh\n{script}\n")
    runtime.chmod(0o755)
    resources = _stage({"runtime_python": str(runtime)})
    plugin = next(module for name, module in sys.modules.items()
                  if name.startswith("hermes_plugins.") and hasattr(module, "ParakeetProvider"))
    monkeypatch.setattr(plugin, "RUNTIME_TIMEOUT_SECONDS", 1, raising=False)
    result = transcribe_audio(str(resources / "speech-0.wav"))
    assert not result["success"] and result["error"] == error, result


def test_runtime_timeout_removes_normalized_audio(tmp_path, monkeypatch, parakeet_runtime_python):
    import sys
    import tempfile

    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None
    scratch, tools, marker = tmp_path / "tmp", tmp_path / "bin", tmp_path / "normalized"
    scratch.mkdir()
    tools.mkdir()
    # Real normalization, then a hang, so the timeout always lands while the
    # child's normalized audio is on disk. The marker names the audio it wrote.
    (tools / "ffmpeg").write_text(
        f'#!/bin/sh\n"{ffmpeg}" "$@" || exit\nfor normalized; do :; done\n'
        f'printf %s "$normalized" > "{marker}"\nexec /bin/sleep 30\n'
    )
    (tools / "ffmpeg").chmod(0o755)
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("TMPDIR", str(scratch))
    monkeypatch.setattr(tempfile, "tempdir", None)
    resources = _stage({"runtime_python": str(parakeet_runtime_python)})
    plugin = next(module for name, module in sys.modules.items()
                  if name.startswith("hermes_plugins.") and hasattr(module, "ParakeetProvider"))
    monkeypatch.setattr(plugin, "RUNTIME_TIMEOUT_SECONDS", 10, raising=False)
    result = transcribe_audio(str(resources / "multi.wav"))
    normalized = marker.read_text()
    assert not result["success"] and result["error"] == "Parakeet runtime timed out after 10s", result
    assert Path(normalized).is_relative_to(scratch), normalized
    assert list(scratch.iterdir()) == [], normalized


def test_declared_dependencies_follow_platform():
    from packaging.requirements import Requirement
    from pm.plugin_declarations import read_python_declaration

    requirements = [Requirement(spec) for spec in
                    read_python_declaration(Path(__file__).resolve().parent.parent).requirements]

    def applicable(machine):
        environment = {"sys_platform": "darwin", "platform_machine": machine}
        return sorted(requirement.name for requirement in requirements
                      if requirement.marker is None or requirement.marker.evaluate(environment))

    assert applicable("x86_64") == []
    assert applicable("arm64") == ["numpy", "onnx-asr", "onnxruntime", "soundfile"]
