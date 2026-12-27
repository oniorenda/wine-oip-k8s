import json
import os
import subprocess
import sys
from pathlib import Path

ARTIFACTS = Path("artifacts").resolve()


def run_download(source, target, versions="1"):
    env = dict(os.environ, MODEL_URL=source.as_uri(), MODEL_PATH=str(target), MODEL_VERSIONS=versions)
    return subprocess.run([sys.executable, "download_model.py"], env=env, capture_output=True, text=True)


def test_download_and_skip_second_time(tmp_path):
    target = tmp_path / "wine"
    first = run_download(ARTIFACTS, target)
    assert first.returncode == 0, first.stdout + first.stderr
    assert (target / "1" / "model.onnx").read_bytes() == (ARTIFACTS / "1" / "model.onnx").read_bytes()
    assert (target / "1" / "metadata.json").exists()

    second = run_download(ARTIFACTS, target)
    assert second.returncode == 0
    assert "nothing to do" in second.stdout


def test_download_rejects_wrong_checksum(tmp_path):
    source = tmp_path / "source"
    (source / "1").mkdir(parents=True)
    (source / "1" / "model.onnx").write_bytes((ARTIFACTS / "1" / "model.onnx").read_bytes() + b"x")
    (source / "1" / "metadata.json").write_text((ARTIFACTS / "1" / "metadata.json").read_text())
    result = run_download(source, tmp_path / "wine")
    assert result.returncode == 1
    assert not (tmp_path / "wine" / "1" / "model.onnx").exists()


def test_download_rejects_wrong_version(tmp_path):
    source = tmp_path / "source"
    (source / "2").mkdir(parents=True)
    (source / "2" / "model.onnx").write_bytes((ARTIFACTS / "1" / "model.onnx").read_bytes())
    (source / "2" / "metadata.json").write_text((ARTIFACTS / "1" / "metadata.json").read_text())
    result = run_download(source, tmp_path / "wine", versions="2")
    assert result.returncode == 1
