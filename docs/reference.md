# Parakeet reference

## Decoder behavior

The provider registers with Hermes even when its decoding dependencies are missing. When selected, it reports missing dependencies or an invalid model path as a transcription error. It does not install dependencies, download models, or switch providers during transcription.

`ffmpeg` normalizes supported audio to mono at 16 kHz. The decoder uses consecutive 20-second windows to bound memory. The windows do not overlap. The decoder keeps repeated speech, but it may lose words that cross a window boundary. It does not align timestamps or support languages other than English.

## Intel macOS runtime

The plugin skips its Python dependencies on Intel Macs because ONNX Runtime does not ship the required wheel for the Hermes interpreter there. Use a separate Python 3.13 interpreter with the ONNX Runtime version pinned in `intel_runtime/`.

From the Hermes checkout, run the following command. Use the absolute path to the Python interpreter that runs the Hermes package manager as `PM_PY`. Set `PLUGIN` to the installed plugin directory. Set `RUNTIME_DIR` to a new directory and `PY313` to the absolute path of an existing Python 3.13 interpreter.

```bash
"$PM_PY" -B -m pm.build_env --source "$PLUGIN/intel_runtime" \
  --out "$RUNTIME_DIR" --python "$PY313"
```

Set `stt.parakeet.runtime_python` to the absolute path of `bin/python` inside `RUNTIME_DIR`. Each call starts one child process, which loads the model, decodes the audio, and exits. The parent stops the child after 300 seconds and reports timeouts or child failures as transcription errors.

To disable the separate runtime, remove `runtime_python` from your configuration. On Intel Macs, the in-process decoder reports missing dependencies if they are unavailable in the Hermes interpreter.

## Test setup

The suite runs against a Hermes source checkout and uses real audio and model files. It checks plugin selection, both decoding paths, errors, and cleanup after a timeout.

Set `RESOURCES` to an absolute path containing the following files:

- `model/` with the five full-precision files listed in the [README](../README.md#install).
- `speech-0.wav` with the phrase "the apostle of the middle classes".
- `speech-1.wav` with the phrase "less interesting than his".
- `multi.wav` with the first clip padded with silence to 20 seconds, then the second clip.

Record the two English phrases or generate them with a speech synthesizer. Keep each clip shorter than 20 seconds. The suite writes transcript receipts outside the repository. Use audio you are willing to keep in those receipts.

For example, on macOS with `ffmpeg` on `PATH`:

```bash
say -v Samantha -o "$RESOURCES/speech-0.aiff" 'The apostle of the middle classes.'
say -v Samantha -o "$RESOURCES/speech-1.aiff" 'This is less interesting than his other story.'
ffmpeg -i "$RESOURCES/speech-0.aiff" -ar 16000 -ac 1 "$RESOURCES/speech-0.wav"
ffmpeg -i "$RESOURCES/speech-1.aiff" -ar 16000 -ac 1 "$RESOURCES/speech-1.wav"
ffmpeg -i "$RESOURCES/speech-0.wav" -i "$RESOURCES/speech-1.wav" \
  -filter_complex '[0:a]apad=whole_dur=20[a];[a][1:a]concat=n=2:v=0:a=1' \
  -c:a pcm_s16le "$RESOURCES/multi.wav"
```

Set `HOST` and `PLUGIN` to the absolute paths of your Hermes and plugin checkouts. Set `WORK` to a new directory outside your live Hermes home and both repositories. Set `TOOLS` to the installed Hermes tool store, such as `$HOME/.hermes/tools`. The recipe copies Python, `uv` and `ffmpeg` from that store without modifying it. On Intel, also set `PY313` to an existing Python 3.13 interpreter by absolute path.

```bash
mkdir -p "$WORK/home/tools" "$WORK/userhome" "$WORK/tmp/test_parakeet" \
  "$WORK/evidence" "$WORK/uv-cache"
python3 - "$TOOLS" "$WORK/home/tools" <<'PY'
import json
import shutil
import sys
from pathlib import Path

source, target = map(Path, sys.argv[1:])
facts = json.loads((source / "facts.json").read_text())
packages = {name: facts["packages"][name] for name in ("python", "uv", "ffmpeg")}
for record in packages.values():
    entry = record["entry"]
    shutil.copytree(source / entry, target / entry, symlinks=True)
(target / "facts.json").write_text(json.dumps({"schema": facts["schema"], "packages": packages}))
PY
TOOL_COPY="$WORK/home/tools"
entry() {
  python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["packages"][sys.argv[2]]["entry"])' \
    "$TOOL_COPY/facts.json" "$1"
}
PM_PY="$TOOL_COPY/$(entry python)/bin/python3"
FFMPEG_DIR="$TOOL_COPY/$(entry ffmpeg)"
env -i HOME="$WORK/userhome" PATH=/usr/bin:/bin "$PM_PY" -B -c 'import encodings'
cd "$HOST"
pm_build() {
  env -i HOME="$WORK/userhome" PATH=/usr/bin:/bin HERMES_HOME="$WORK/home" \
    HERMES_RUNTIME_DIR="$TOOL_COPY" TMPDIR="$WORK/tmp" \
    "$PM_PY" -B -m pm.build_env --cache "$WORK/uv-cache" "$@"
}
```

On Apple silicon, build the test environment and reuse it for the child-process tests:

```bash
pm_build --requirements "$PLUGIN/tests/requirements-test-arm.txt" \
  --out "$WORK/test-venv" --python "$PM_PY"
RUNTIME_PY="$WORK/test-venv/bin/python"
```

On Intel macOS, build both environments with Python 3.13:

```bash
pm_build --requirements "$PLUGIN/tests/requirements-test-intel.txt" \
  --out "$WORK/test-venv" --python "$PY313"
pm_build --source "$PLUGIN/intel_runtime" --out "$WORK/intel-runtime" --python "$PY313"
RUNTIME_PY="$WORK/intel-runtime/bin/python"
```

Define `gate` and run the [test command](../README.md#tests) from the Hermes checkout:

```bash
gate() {
  env -i HOME="$WORK/userhome" PATH="$FFMPEG_DIR:/usr/bin:/bin:/usr/sbin:/sbin" \
    HERMES_HOME="$WORK/home" HERMES_RUNTIME_DIR="$TOOL_COPY" TMPDIR="$WORK/tmp" \
    HERMES_PYTHON="$WORK/test-venv/bin/python" /bin/bash scripts/run_tests.sh "$@"
}
```

Check that the runner uses `$WORK/test-venv/bin/python`. Check the JUnit XML in `$WORK/evidence` for failures, errors and skips. The runner disables file retries with `--file-retries 0`. It may leave ignored bytecode files in your plugin checkout.
