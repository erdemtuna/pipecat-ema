# Devices

## Choosing a device

| `device` | Runs on |
|---|---|
| `"auto"` (default) | The first CUDA GPU if PyTorch sees one, otherwise the CPU. |
| `"cpu"` | The CPU. |
| `"cuda"`, `"cuda:N"` | A CUDA GPU. |

The device follows PyTorch's device strings, and the value is passed to
`ema_lightning.EMA(device=...)` as given (`"auto"` is resolved first, the same
way EMA Lightning resolves it).

## Installing PyTorch

ema-lightning 1.3.0 depends on `torch>=2.6`, the first release with the fix for
CVE-2025-32434. Which build you get decides which devices work:

- **CPU only.** On Linux the default PyTorch wheel includes CUDA and pulls in
  about 1.5 GB of NVIDIA packages. Install the CPU build first:

  ```sh
  pip install torch --index-url https://download.pytorch.org/whl/cpu
  pip install pipecat-ema
  ```

  The default wheels on Windows and macOS are CPU builds already.
- **NVIDIA GPU.** Install a CUDA build of PyTorch for your driver with the
  [PyTorch install selector](https://pytorch.org/get-started/locally/), then
  `pip install pipecat-ema`.

With uv, pin the index in `pyproject.toml` the way you would for any PyTorch
project ([uv's PyTorch guide](https://docs.astral.sh/uv/guides/integration/pytorch/)).

## `lightning` on a GPU

`EMATTSService(device="cuda", lightning=True)` calls EMA Lightning's
`lightning()` when the model loads: it compiles the model, records CUDA graphs,
checks them against the plain path and measures a batch size. This takes a while
once per process and makes synthesis faster afterwards. On CPU the argument is
ignored. Speed figures are in EMA Lightning's
[performance notes](https://github.com/canberk7/ema-lightning/blob/main/PERFORMANCE.md).

## Model loading and warmup

The model is loaded once per device and process, and shared by every
`EMATTSService` that uses that device, so several pipelines in one process do not
load it again. Pass `model=` to use an `EMA` you loaded yourself.

Importing PyTorch and loading the model can take several seconds; on a cold
Windows laptop, importing PyTorch alone took 12–21 seconds in our tests. With
`warmup=True` (the default) this happens in the background as soon as the
pipeline starts: the service loads the model and synthesizes one short phrase,
so the first real sentence does not pay for loading or first use. The pipeline
itself starts immediately. A reply that comes before the warmup finishes waits
for it; it is not dropped.

The first load downloads the weights (about 34 MB) from
[Hugging Face](https://huggingface.co/canberkkkkkk/ema-lightning) into the
Hugging Face cache. Once they are cached, set `HF_HUB_OFFLINE=1` to run without
Hub requests. To fetch them ahead of time, for example while building a
container image:

```python
from pipecat_ema import load_model

load_model("cpu")
```

`load_model(device, lightning=False)` returns the same shared model the service
uses. If loading fails, the failure is not cached and the next sentence tries
again.
