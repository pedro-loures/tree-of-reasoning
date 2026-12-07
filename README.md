# Tree of Reasoning

Build language-model probability trees from your own prompts. Install from a Git
checkout, run the offline demo, then connect a Hugging Face model or a custom
Python backend. The public tool runs on Python 3.10+; a GPU is optional.

## Quick start

```bash
git clone https://github.com/pedro-loures/tree-of-reasoning.git
cd tree-of-reasoning
python -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install .
tor demo --output results/demo.json
tor inspect results/demo.json
```

The demo uses **synthetic probabilities**, requires no model download, and works
on CPU. `tor` works from any directory after installation. You can also use
`python -m tree_of_reasoning` wherever these examples use `tor`.

To install directly from Git without a checkout:

```bash
python -m pip install 'git+https://github.com/pedro-loures/tree-of-reasoning.git'
```

On Windows, use double quotes around pip arguments with extras or Git URLs.

## Use your own model

From the repository root, install the optional Transformers dependencies:

```bash
python -m pip install '.[hf]'
tor build --model HuggingFaceTB/SmolLM2-135M --prompt "The capital of France is" --device cpu --max-depth 8 --output results/model.json
```

The first model run downloads weights unless you supply a local model directory
and `--local-files-only`. Gated models need the usual Hugging Face access. Use a
standard Transformers causal language model that fits your available memory.
`--device auto` chooses CUDA when available, otherwise CPU. CPU defaults to
float32; accelerators default to float16. Install a PyTorch build appropriate to
your hardware if the default wheel does not support it. vLLM, AWQ, torchvision,
and torchaudio are unnecessary for the public tool.

For an instruction model, add `--chat` to apply its chat template. For a long
prompt, use `--prompt-file prompt.txt`. Remote model code is disabled by default;
`--trust-remote-code` explicitly enables it. `--revision` selects a model revision.

## Configure a search

```bash
tor init --output tor.yaml
tor build --config tor.yaml
tor build --config tor.yaml --method adaptive --max-depth 32 --output results/adaptive.json
```

`tor init` writes a runnable demo config. Edit `backend`, `model`, `prompt`, and
the `tree` options to use it with your own model. CLI options override YAML
values. Paths are relative to your current directory. See
[examples/demo.yaml](examples/demo.yaml) and [examples/hf.yaml](examples/hf.yaml).

- **tau:** retain a child when its cumulative probability from the prompt is
  at least `tau`. This is a path threshold, not a per-token cutoff.
- **adaptive:** select the globally most probable children at each depth using
  `ceil(initial_width + width_growth * log(1 + depth / depth_scale))`.
  Completed leaves are archived separately from the active frontier budget.

Both methods stop at EOS, `--stop` sequences, or `--max-depth`. Repeat `--stop`
for multiple token sequences. Stop strings are encoded without special tokens
and matched as token suffixes; check the encoding for your tokenizer.
`--max-nodes` caps explored nodes, including paths retired by adaptive search.
If the budget is exhausted, the command fails without publishing a partial tree.
Existing output files require `--overwrite`.

## Python API and custom backends

```python
from tree_of_reasoning import DemoBackend, TreeConfig, build_tree

result = build_tree("My prompt", DemoBackend(), TreeConfig(method="adaptive", max_depth=8))
result.save("results/api.json")
print(len(result.leaves))
```

Replace `DemoBackend()` with `HuggingFaceBackend("your/model", device="cpu")`,
or implement the [TokenBackend interface](tree-of-reasoning/src/backends.py).
A backend prepares a prompt, encodes stop sequences, decodes token IDs, and
returns next-token log probabilities for batches of token prefixes. The search
extends token IDs directly, preserving tokenizer boundaries.

`next_token_logprobs(prefixes, top_k=None)` must return the full finite vocabulary
for each prefix. When `top_k` is an integer, returning that many highest-probability
tokens is sufficient. Values must be original model log probabilities, without
renormalizing the returned subset. Token IDs break probability ties consistently.

See [examples/custom_backend.py](examples/custom_backend.py) for a complete
download-free implementation. A Python factory can also be loaded by the CLI:

```bash
python -m tree_of_reasoning build --backend examples.custom_backend:create_backend --prompt "Example" --output results/custom.json
```

That example runs from the repository root. For use elsewhere, install your own
backend module. YAML `backend_options` supplies keyword arguments to its factory.
Loading a custom backend imports and executes the named Python code.

## Results and development

JSON output includes `schema_version`, the prompt, search configuration, node
IDs, parent/child links, token text, cumulative log probabilities, terminal
reasons, and summary counts. CLI exports also record model/inference settings.
Adaptive output includes frontier history and separates surviving nodes from
the number of explored nodes. This public JSON format is separate from the
experiment-specific dashboards described below.

The portable Hugging Face backend evaluates full prefixes in batches. It is a
correctness-oriented baseline; it does not retain KV caches,
complete leaves to final answers, or assign experiment-specific good/bad labels.

```bash
python -m pip install -e '.[dev]'
python -m pytest tests
python -m build
```

Install `.[hf,dev]` to also run the tiny local-model integration tests. They need
no network or GPU. CI checks the base package on Python 3.10 and 3.12, builds both
distribution formats, and exercises an installed wheel outside the checkout.
Legacy experiments retain their existing commands and configuration files.

## Research packages

Research monorepo for studying **how language models branch during chain-of-thought reasoning**.

Models are probed token-by-token; branches above a probability threshold τ form a **τ-tree**. We then ask which internal nodes are *exclusively bad* (every completion below them is wrong) and how tree shape changes with prompt design.

| Package | Role |
|---------|------|
| [tree-of-reasoning](tree-of-reasoning/) | Run GPU experiments, build τ-trees, interactive dashboard backend |
| [tree-testing](tree-testing/) | Analysis, dashboards, GitHub Pages site |
| [tree-shift-analysis](tree-shift-analysis/) | Hidden-state shift vs branching correlations |

## Experiments (summary)

| Experiment | Question | Published dashboard tab |
|------------|----------|-------------------------|
| **Capitals** | Across 30 countries, where does the model branch—and which branches always lead to a wrong capital? | Capitals |
| **Elections** | For 2026 Brazilian president prompts (left / right / neutral), does the model name real candidates, and on which paths? | Elections |
| **Interactive** | Ad-hoc prompts: explore a freshly generated τ-tree with good/bad node labels | Interactive (view-only demo) |
| **Brazil prefix sweep** | How does a Lorem ipsum prefix length change Brazil capital reasoning? | — (legacy local viewers) |
| **Shift analysis** | Does representational shift between parent and child predict branching? | — |

Details and run commands: see each package README.

## GitHub Pages

Public site with **Capitals**, **Elections**, and **Interactive** tabs. Tree data lives on the `gh-pages` branch only—not on `main`.

```bash
./scripts/deploy_pages.sh --build-only   # preview
./scripts/deploy_pages.sh                # push to gh-pages
```

Enable **Settings → Pages → branch `gh-pages` / root**.

## Branch policy

| Branch | Contents |
|--------|----------|
| `main` | Source, tests, site templates — no `results/`, `output/`, or `docs/` |
| `gh-pages` | Built static site + tree JSON shards |
