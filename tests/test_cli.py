import json
import os
import subprocess
import sys

import pytest

from tree_of_reasoning.cli import main


def test_demo_and_inspect(tmp_path, capsys):
    path = tmp_path / "tree.json"
    assert main(["demo", "--output", str(path)]) == 0
    assert main(["inspect", str(path)]) == 0
    assert "nodes" in capsys.readouterr().out
    original = path.read_bytes()
    assert main(["demo", "--output", str(path)]) == 1
    assert path.read_bytes() == original
    assert "--overwrite" in capsys.readouterr().err
    assert main(["demo", "--output", str(path), "--overwrite"]) == 0


def test_starter_config_and_overrides(tmp_path):
    config = tmp_path / "tor.yaml"
    output = tmp_path / "tree.json"
    assert main(["init", "--output", str(config)]) == 0
    assert main(["init", "--output", str(config)]) == 1
    assert main(["build", "--config", str(config), "--method", "adaptive",
                 "--max-depth", "2", "--output", str(output)]) == 0
    record = json.loads(output.read_text())
    assert record["config"]["method"] == "adaptive"
    assert record["tree"]["max_depth"] <= 2


@pytest.mark.parametrize("text", [
    "[]", "prompt: hi\nunknown: value", "backend: demo\nprompt: hi\ntree: []",
    "backend: demo\nprompt: hi\ntree:\n  max_dept: 2",
    "backend: demo\nprompt: hi\ntree:\n  tau: null",
    "backend: demo\nprompt: hi\nchat: 'false'", "backend: demo\nprompt: 123",
    "backend: demo\nprompt: hi\nbackend_options: []",
    "backend: demo\nprompt: [unfinished",
    "backend: demo\nprompt: hi\nbackend_options:\n  typo: 1",
])
def test_invalid_config_reports_error_without_traceback(tmp_path, capsys, text):
    config = tmp_path / "tor.yaml"
    config.write_text(text)
    assert main(["build", "--config", str(config)]) == 1
    err = capsys.readouterr().err
    assert err.startswith("tor:") and "Traceback" not in err


def test_missing_prompt_model_and_budget_failure(tmp_path, capsys):
    output = tmp_path / "tree.json"
    assert main(["build"]) == 1
    assert "prompt" in capsys.readouterr().err
    assert main(["build", "--prompt", "hi"]) == 1
    assert "--model" in capsys.readouterr().err
    assert main(["demo", "--max-nodes", "1", "--output", str(output)]) == 1
    assert not output.exists()


def test_prompt_file_and_custom_backend_factory(tmp_path, monkeypatch):
    plugin = tmp_path / "local_plugin.py"
    plugin.write_text("from tree_of_reasoning import DemoBackend\n"
                      "def create(*, check):\n    assert check == 42\n    return DemoBackend()\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Olá, mundo!", encoding="utf-8")
    config = tmp_path / "tor.yaml"
    config.write_text("backend: local_plugin:create\nbackend_options:\n  check: 42\n")
    output = tmp_path / "tree.json"
    assert main(["build", "--config", str(config), "--prompt-file", str(prompt),
                 "--output", str(output)]) == 0
    assert json.loads(output.read_text())["prompt"] == "Olá, mundo!"


def test_public_import_and_demo_do_not_import_heavy_dependencies(tmp_path):
    code = """
import sys
import tree_of_reasoning
from tree_of_reasoning.cli import main
assert main(['demo', '--output', sys.argv[1]]) == 0
assert not {'torch', 'transformers', 'vllm', 'numpy'} & sys.modules.keys()
assert 'src' not in sys.modules
"""
    # Do not inherit a source-tree PYTHONPATH; validate the installed namespace.
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    subprocess.run([sys.executable, "-c", code, str(tmp_path / "demo.json")],
                   cwd=tmp_path, env=env, check=True, capture_output=True, text=True)
