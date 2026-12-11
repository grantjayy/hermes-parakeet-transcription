# Hermes Parakeet Transcription

This Hermes plugin transcribes English voice messages with NVIDIA Parakeet TDT 0.6B v2. It runs on your machine and returns plain text to Hermes.

## Why

- Use Parakeet instead of the transcription engines that ship with Hermes.
- Keep audio on your machine instead of sending it to a transcription service.
- Transcribe without an API key or per-minute API fees.

## Requirements

- [Hermes Agent v1.0.2](https://github.com/NousResearch/hermes-agent/releases/tag/v1.0.2) or [Hermes Agent Oren](https://github.com/grantjayy/hermes-agent-oren). The plugin uses Hermes’s native transcription provider API. No Oren-specific code is required.
- `ffmpeg`, an audio converter, on your `PATH`.
- The five full-precision model files listed below. You do not need an account or an API key.
- On Intel Macs, Python 3.13 for the [separate decoder runtime](docs/reference.md#intel-macos-runtime).

## Install

1. Run `hermes plugins install grantjayy/hermes-parakeet-transcription`.
2. If the plugin is disabled, run `hermes plugins enable hermes-parakeet-transcription`. Hermes installs the declared Python dependencies when you enable the plugin.
3. From the [Parakeet model repository](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx/tree/main), download `config.json`, `encoder-model.onnx`, `encoder-model.onnx.data`, `decoder_joint-model.onnx` and `vocab.txt`. Keep them together in one directory.
4. On Intel Macs, build the [separate decoder runtime](docs/reference.md#intel-macos-runtime) before configuring the plugin.
5. Apply the configuration below in your Hermes `config.yaml`. Set `model_path` to the directory you created. On Intel Macs, set `runtime_python` too. Restart the running Hermes session or gateway.

## Configuration

Merge these settings into your existing configuration. Keep other entries in `plugins.enabled`. Hermes selects Parakeet only when you set `stt.provider` to `parakeet`.

```yaml
plugins:
  enabled: [hermes-parakeet-transcription]
stt:
  provider: parakeet
  parakeet:
    model: nemo-parakeet-tdt-0.6b-v2
    language: null
    execution_provider: CPUExecutionProvider
    is_quantized: false
    quantization: full
    model_path: null
    runtime_python: null
```

- `plugins.enabled`: include this plugin in the list of enabled plugins.
- `stt.provider`: selects the Parakeet provider. Installing the plugin does not change your provider.
- `model`: the only supported model. Parakeet uses it when you omit this setting.
- `language`: optional language hint. Use `en` or an English locale such as `en-US`. Without a hint, the model still transcribes English only.
- `execution_provider`: the engine that runs the model. Only `CPUExecutionProvider` is supported.
- `is_quantized`: documents the full-precision setting. The decoder does not read this flag or support reduced-precision models.
- `quantization`: the model precision. Only `full` is supported.
- `model_path`: set this to the local directory holding the five model files. If unset, transcription reports an error and does not download a model.
- `runtime_python`: the absolute path to the separate interpreter on Intel Macs. When unset, decoding runs inside Hermes.

## How it works

Hermes sends the audio file to the selected provider. `ffmpeg` converts the audio to mono at 16 kHz. The decoder processes it in consecutive 20-second windows.

Parakeet joins the text from those windows in order. It does not return timestamps or switch to another provider on failure. See the [reference](docs/reference.md) for details.

## Tests

From the Hermes checkout, run this command after following the [test setup](docs/reference.md#test-setup):

```bash
gate "$PLUGIN/tests/test_parakeet.py" -j 1 --file-retries 0 --file-timeout 900 \
  --scratch-directory "$WORK/tmp/test_parakeet" -- -p no:cacheprovider \
  --junitxml="$WORK/evidence/test_parakeet.xml" \
  --parakeet-resources="$RESOURCES" \
  --parakeet-receipt="$WORK/evidence/parakeet.json" \
  --parakeet-runtime-python="$RUNTIME_PY"
```

## License

The plugin is [MIT licensed](LICENSE). The [model weights](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx) are separate and use CC BY 4.0.
