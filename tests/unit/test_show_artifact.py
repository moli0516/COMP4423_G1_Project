"""show_artifact must read the current ModelArtifact schema."""

import importlib.util
import json
from pathlib import Path


def load_script():
    path = Path(__file__).parents[2] / "scripts" / "show_artifact.py"
    spec = importlib.util.spec_from_file_location("show_artifact", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_show_artifact_reads_pr8_artifact(capsys):
    artifact = Path(__file__).parents[2] / "runs" / "experiments" / "E0_baseline" / "artifact.json"
    assert artifact.is_file(), "PR #8's E0 baseline artifact is missing"

    assert load_script().main([str(artifact)]) == 0

    expected = json.loads(artifact.read_text(encoding="utf-8"))["dataset_yaml_sha256"]
    assert f"yaml sha256: {expected}" in capsys.readouterr().out
