# Contributing

Report voice and reading problems (how a word, number or date sounds) to
[EMA Lightning](https://github.com/canberk7/ema-lightning/issues); this package
passes the text to it as written. Report Pipecat integration problems here, with
a minimal example: the text, your settings and device, what you heard or which
frames you saw, what you expected, and your Pipecat, ema-lightning, PyTorch and
Python versions. Do not include credentials or private customer text.

## Set up

Install [uv](https://docs.astral.sh/uv/), then:

```sh
git clone https://github.com/erdemtuna/pipecat-ema.git
cd pipecat-ema
uv sync --group dev
```

On Linux without an NVIDIA GPU, install CPU PyTorch into the environment before
`uv sync`, as CI does:

```sh
uv venv
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -e . --group dev
```

## Checks

```sh
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

The tests use a fake model and need no weights. Two smoke tests run the real
model; they are skipped unless you ask for them:

```sh
PIPECAT_EMA_REAL_MODEL=1 uv run pytest tests/test_real_model.py -s
```

`PIPECAT_EMA_DEVICE` picks the device (default `cpu`) and `PIPECAT_EMA_WAV` saves
the audio. CI runs the other tests against Pipecat 1.12.0 and 1.19.0 on Python
3.11–3.14 on Ubuntu and Windows, lint, and a build with `twine check --strict`.

## Code layout

| Path | Contents |
|---|---|
| `src/pipecat_ema/tts.py` | `EMATTSService` and `EMATTSSettings` |
| `src/pipecat_ema/_model.py` | The shared model cache (`load_model`), PCM16 conversion and the bridge from EMA Lightning's cancellable `Stream` to asyncio |
| `tests/test_tts.py` | The service in Pipecat pipelines with a fake model: streaming, interruption, the 1.12 context keepalive, errors, devices, settings |
| `tests/test_real_model.py` | The opt-in real-model smoke tests: speech, and an interruption cancelling the EMA stream |
| `examples/` | See the [examples guide](https://github.com/erdemtuna/pipecat-ema/blob/main/examples/README.md) |

The service must not normalize text itself (EMA Lightning does), must not block
the event loop, and must not raise into Pipecat: failures become `ErrorFrame`s.
Docstrings follow Pipecat's conventions (Google style, checked by ruff's `D`
rules).

## Releasing

1. Set `version` in `pyproject.toml` and `__version__` in
   `src/pipecat_ema/__init__.py`, and date the entry in `CHANGELOG.md`.
2. Merge to `main` with CI green.
3. Publish a GitHub release tagged `v<version>` on that commit, with the
   changelog entry as notes.

Publishing the release runs [`release.yml`](https://github.com/erdemtuna/pipecat-ema/blob/main/.github/workflows/release.yml),
which checks that the tag matches the package version, builds the sdist and
wheel, and uploads them to PyPI with trusted publishing (environment `pypi`).
