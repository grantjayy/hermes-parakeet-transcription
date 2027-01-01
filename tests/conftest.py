"""Load isolation fixtures from the selected Hermes test host."""

import importlib.util
import os
import sys
from pathlib import Path

import pytest

# A failing test can print its environment, and pytest then writes it into the log. Only these names stay, so a key from
# the shell that starts the suite cannot get there. This comes before Hermes is imported: it reads the environment too.
_KEPT_NAMES = frozenset((
    "PATH", "HOME", "TMPDIR", "LANG", "TERM", "TZ", "USER", "LOGNAME", "SHELL", "VIRTUAL_ENV", "CI", "GITHUB_ACTIONS",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "HERMES_AGENT_REPO", "HERMES_HOME",
    "LC_ALL", "LC_CTYPE", "LC_COLLATE", "LC_MESSAGES", "LC_MONETARY", "LC_NUMERIC", "LC_TIME",
    "PYTHONPATH", "PYTHONHOME", "PYTHONHASHSEED", "PYTHONUTF8", "PYTHONIOENCODING", "PYTHONUNBUFFERED", "PYTHONWARNINGS",
    "PYTHONDONTWRITEBYTECODE", "PYTHONPYCACHEPREFIX",
    "PYTEST_ADDOPTS", "PYTEST_PLUGINS", "PYTEST_DISABLE_PLUGIN_AUTOLOAD", "PYTEST_DEBUG_TEMPROOT", "PYTEST_VERSION",
    "PYTEST_CURRENT_TEST", "PYTEST_XDIST_WORKER", "PYTEST_XDIST_WORKER_COUNT", "PYTEST_XDIST_TESTRUNUID",
    # The host's conftest and runner hand these over.
    "HERMES_SCRATCH_DIR", "HERMES_GATEWAY_LOCK_DIR", "HERMES_DISABLE_LAZY_INSTALLS", "HERMES_TEST_POOLED_REPORT",
    "HERMES_TEST_SHUFFLE_SEED",
    # Windows cannot start a process or find its folders without these.
    "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "PATHEXT", "TEMP", "TMP", "USERPROFILE", "USERNAME", "APPDATA",
    "LOCALAPPDATA", "PROGRAMDATA", "PROGRAMFILES",
))
for _name in list(os.environ):
    if _name.upper() not in _KEPT_NAMES:
        del os.environ[_name]

# The host's scripts/run_tests.sh strips the environment and runs from its own
# checkout, so the working directory is the host unless the variable survives.
_requested_host = os.environ.get("HERMES_AGENT_REPO")
_host = Path(_requested_host).resolve() if _requested_host else Path.cwd().resolve()
_host_source = "HERMES_AGENT_REPO" if _requested_host else "working directory"
_host_conftest = _host / "tests" / "conftest.py"
if (
    not (_host / "hermes_constants.py").is_file()
    or not (_host / "scripts" / "run_tests.sh").is_file()
    or not _host_conftest.is_file()
    or _host_conftest == Path(__file__).resolve()
):
    raise RuntimeError(
        f"{_host_source} {_host} is not a Hermes test host: expected hermes_constants.py, "
        "scripts/run_tests.sh and a tests/conftest.py other than this plugin's"
    )
_spec = importlib.util.spec_from_file_location("hermes_host_conftest", _host_conftest)
if _spec is None or _spec.loader is None:
    raise RuntimeError(f"Unable to load Hermes host conftest: {_host_conftest}")
for _path in (str(_host / "tests"), str(_host)):
    while _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)
for _module_name in tuple(sys.modules):
    if _module_name == "hermes_cli" or _module_name.startswith("hermes_cli."):
        del sys.modules[_module_name]
importlib.invalidate_caches()
import hermes_cli as _host_hermes_cli
if not str(_host / "hermes_cli") in _host_hermes_cli.__path__:
    raise RuntimeError(f"Selected host imported the wrong hermes_cli package: {_host_hermes_cli.__file__}")
_host_module = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _host_module
_spec.loader.exec_module(_host_module)
globals().update(
    {name: value for name, value in vars(_host_module).items() if not name.startswith("__")}
)

# scripts/run_tests.sh drops unlisted environment variables but forwards pytest
# flags, so the local model and audio location arrive as options.
_INPUTS = {
    "--parakeet-resources": "PARAKEET_TEST_RESOURCES",
    "--parakeet-receipt": "PARAKEET_TEST_RECEIPT",
}


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("parakeet real transcription inputs")
    group.addoption(
        "--parakeet-resources",
        default=None,
        help="absolute directory holding speech-0.wav, speech-1.wav, multi.wav and model/",
    )
    group.addoption(
        "--parakeet-receipt",
        default=None,
        help="absolute file path that receives the raw transcription results",
    )
    group.addoption(
        "--parakeet-runtime-python",
        default=None,
        help="absolute path to the Python 3.13 runtime interpreter built from intel_runtime/",
    )


def _absolute_input(request: pytest.FixtureRequest, option: str) -> Path:
    value: object = request.config.getoption(option)
    if not isinstance(value, str) or not value:
        raise pytest.UsageError(
            f"{option} is required for the real Parakeet transcription test"
        )
    path = Path(value)
    if not path.is_absolute():
        raise pytest.UsageError(f"{option} must be an absolute path; got {value!r}")
    return path


@pytest.fixture(autouse=True)
def _parakeet_inputs(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    _hermetic_environment: None,
) -> None:
    resources = _absolute_input(request, "--parakeet-resources")
    receipt = _absolute_input(request, "--parakeet-receipt")
    if not resources.is_dir():
        raise pytest.UsageError(f"--parakeet-resources is not a directory: {resources}")
    if not receipt.parent.is_dir():
        raise pytest.UsageError(
            f"--parakeet-receipt parent directory does not exist: {receipt.parent}"
        )
    monkeypatch.setenv(_INPUTS["--parakeet-resources"], str(resources))
    monkeypatch.setenv(_INPUTS["--parakeet-receipt"], str(receipt))


@pytest.fixture
def parakeet_runtime_python(request: pytest.FixtureRequest) -> Path:
    interpreter = _absolute_input(request, "--parakeet-runtime-python")
    if not interpreter.is_file():
        raise pytest.UsageError(f"--parakeet-runtime-python is not a file: {interpreter}")
    return interpreter
