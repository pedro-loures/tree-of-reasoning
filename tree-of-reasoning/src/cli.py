"""Installable command line interface; heavy dependencies load only on demand."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from dataclasses import fields
from pathlib import Path

from . import __version__
from .api import TreeLimitError, build_tree
from .backends import DemoBackend, HuggingFaceBackend
from .config import TreeConfig

STARTER_CONFIG = """# Run with: tor build --config tor.yaml
# This synthetic demo needs no model download. For a real model set backend: hf,
# model: <Hugging Face model ID or local directory>, and install: pip install '.[hf]'
backend: demo
prompt: "Explore the next-token branches."
output: results/tree.json
device: auto
dtype: auto
chat: false
tree:
  method: tau
  tau: 0.01
  max_depth: 16
  max_nodes: 10000
  batch_size: 4
  # Adaptive mode selects a global frontier by cumulative log probability:
  initial_width: 4
  width_growth: 2.0
  depth_scale: 10.0
  stop: []
"""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tor", description="Build language-model probability trees")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    for command, help_text in (("build", "Build a tree with a model or custom backend"),
                               ("demo", "Build a synthetic tree without downloads")):
        p = commands.add_parser(command, help=help_text, argument_default=argparse.SUPPRESS)
        p.add_argument("--config", type=Path, help="YAML config; explicit CLI flags override it")
        prompt = p.add_mutually_exclusive_group()
        prompt.add_argument("--prompt")
        prompt.add_argument("--prompt-file", type=Path, help="UTF-8 file containing the prompt")
        p.add_argument("--backend", help="hf, demo, or Python module:factory")
        p.add_argument("--model", help="Hugging Face model ID or local directory")
        p.add_argument("--device", help="auto (CUDA if available), cpu, cuda, cuda:0, or mps")
        p.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"])
        p.add_argument("--chat", action=argparse.BooleanOptionalAction, help="Apply the model chat template")
        p.add_argument("--trust-remote-code", action=argparse.BooleanOptionalAction)
        p.add_argument("--local-files-only", action=argparse.BooleanOptionalAction)
        p.add_argument("--revision", help="Model revision or commit")
        p.add_argument("--method", choices=["tau", "adaptive"])
        p.add_argument("--tau", type=float, help="Cumulative path probability threshold")
        p.add_argument("--max-depth", type=int)
        p.add_argument("--max-nodes", type=int)
        p.add_argument("--batch-size", type=int)
        p.add_argument("--initial-width", type=int)
        p.add_argument("--width-growth", type=float)
        p.add_argument("--depth-scale", type=float)
        p.add_argument("--stop", action="append", help="Token stop sequence; repeat for multiple sequences")
        p.add_argument("--output", type=Path, help="JSON destination (default: results/tree.json)")
        p.add_argument("--overwrite", action="store_true", help="Replace an existing output")
    init = commands.add_parser("init", help="Write an editable starter YAML config")
    init.add_argument("--output", type=Path, default=Path("tor.yaml"))
    inspect = commands.add_parser("inspect", help="Summarize a saved public-API JSON tree")
    inspect.add_argument("path", type=Path)
    return parser


def _settings(args) -> tuple[dict, TreeConfig]:
    cli = vars(args).copy()
    command = cli.pop("command")
    path = cli.pop("config", None)
    raw = {}
    if path:
        import yaml
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML in {path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ValueError("Config must be a YAML mapping")
    allowed = {"backend", "backend_options", "model", "prompt", "output", "device", "dtype",
               "chat", "trust_remote_code", "local_files_only", "revision", "tree"}
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"Unknown config keys: {', '.join(sorted(map(str, unknown)))}")
    tree_values = raw.pop("tree", {})
    if not isinstance(tree_values, dict):
        raise ValueError("tree must be a mapping of TreeConfig fields")
    tree_fields = {f.name for f in fields(TreeConfig)}
    unknown_tree = set(tree_values) - tree_fields
    if unknown_tree:
        raise ValueError(f"Unknown tree config keys: {', '.join(sorted(map(str, unknown_tree)))}")
    for name in tree_fields & cli.keys():
        tree_values[name] = cli.pop(name)
    if "prompt_file" in cli:
        cli["prompt"] = cli.pop("prompt_file").read_text(encoding="utf-8")
    raw.update(cli)
    if command == "demo":
        raw["backend"] = "demo"
        raw.setdefault("prompt", "Explore the next-token branches.")
    raw.setdefault("backend", "hf")
    raw.setdefault("output", "results/tree.json")
    for name in ("backend", "prompt", "output", "device", "dtype", "model", "revision"):
        if name in raw and (not isinstance(raw[name], (str, Path)) or not str(raw[name]).strip()):
            raise ValueError(f"{name} must be a non-empty string")
    for name in ("chat", "trust_remote_code", "local_files_only"):
        if name in raw and not isinstance(raw[name], bool):
            raise ValueError(f"{name} must be true or false")
    if not isinstance(raw.get("backend_options", {}), dict):
        raise ValueError("backend_options must be a mapping of factory keyword arguments")
    if raw["backend"] in {"hf", "demo"} and raw.get("backend_options"):
        raise ValueError("backend_options is only supported for custom backend factories")
    if "prompt" not in raw:
        raise ValueError("Supply --prompt, --prompt-file, or prompt in the YAML config")
    return raw, TreeConfig(**tree_values)


def _backend(settings):
    name = settings["backend"]
    if name == "demo":
        return DemoBackend()
    if name == "hf":
        if not settings.get("model"):
            raise ValueError("Supply --model for the hf backend, or run 'tor demo'")
        keys = ("device", "dtype", "chat", "trust_remote_code", "revision", "local_files_only")
        return HuggingFaceBackend(settings["model"], **{k: settings[k] for k in keys if k in settings})
    module, separator, factory = name.partition(":")
    if not separator or not module or not factory:
        raise ValueError("backend must be 'hf', 'demo', or 'module:factory'")
    create = getattr(importlib.import_module(module), factory)
    return create(**settings.get("backend_options", {}))


def _summary(tree):
    return (f"{tree['node_count']} nodes, {tree['leaf_count']} leaves, "
            f"depth {tree['max_depth']}")


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "init":
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as handle:
                handle.write(STARTER_CONFIG)
            print(f"Wrote {args.output}. Run: tor build --config {args.output}")
        elif args.command == "inspect":
            record = json.loads(args.path.read_text(encoding="utf-8"))
            if not isinstance(record, dict) or record.get("schema_version") != 1:
                raise ValueError("Expected a schema_version=1 tree JSON from tor build/demo")
            print(f"{record['config']['method']} tree: {_summary(record['tree'])}")
        else:
            settings, config = _settings(args)
            output = Path(settings["output"])
            if output.exists() and not settings.get("overwrite", False):
                raise FileExistsError(f"{output} already exists; use --overwrite to replace it")
            backend = _backend(settings)
            print(f"Building {config.method} tree with {settings['backend']}...", file=sys.stderr)
            result = build_tree(settings["prompt"], backend, config)
            # Preserve the model and inference choices for reproducibility.
            result.tree["inference"] = {k: v for k, v in settings.items()
                                        if k not in {"output", "overwrite", "prompt"}}
            result.save(output, overwrite=settings.get("overwrite", False))
            print(f"Saved {_summary(result.tree)} to {output}")
        return 0
    except KeyboardInterrupt:
        print("tor: interrupted", file=sys.stderr)
        return 130
    except (ValueError, TypeError, OSError, ImportError, AttributeError, KeyError, RuntimeError) as exc:
        print(f"tor: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
