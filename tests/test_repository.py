"""Checks on the repository itself: local paths, secrets, file sizes and saved models."""

import re
import subprocess

import numpy as np
import pytest

from src.data.download import sha256
from src.data.store import load_xgboost
from src.settings import ROOT


def repository_files():
    listed = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True)
    if listed.returncode:
        pytest.skip("Not a git checkout")
    return [ROOT / name for name in listed.stdout.splitlines() if (ROOT / name).exists()]


def test_no_local_paths_or_secrets():
    local_path = re.compile(r"(/home/\w+/|/Users/\w+/|[A-Z]:\\\\Users)")
    secret = re.compile(r"(ghp_\w{20,}|AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY)")
    for path in repository_files():
        if (
            path.suffix in {".py", ".md", ".yaml", ".yml", ".toml", ".txt", ".ipynb"}
            and path.name != "test_repository.py"
        ):
            text = path.read_text(encoding="utf-8")
            assert not local_path.search(text) and not secret.search(text), path


def test_no_large_or_raw_files():
    for path in repository_files():
        assert path.stat().st_size < 5_000_000, path
        assert "raw" not in path.relative_to(ROOT).parts or path.name == ".gitkeep", path


def test_checksum(tmp_path):
    (tmp_path / "a").write_bytes(b"abc")
    assert sha256(tmp_path / "a") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


@pytest.mark.parametrize("name", ["demand_forecast", "stockout_risk"])
def test_saved_models_load_and_predict(name):
    import xgboost

    booster = load_xgboost(name)
    predicted = booster.predict(
        xgboost.DMatrix(np.ones((2, booster.num_features())), feature_names=booster.feature_names)
    )
    assert np.isfinite(predicted).all()
