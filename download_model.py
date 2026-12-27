import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

MODEL_URL = os.environ["MODEL_URL"].rstrip("/")
MODEL_PATH = Path(os.environ["MODEL_PATH"])
MODEL_VERSIONS = [v.strip() for v in os.getenv("MODEL_VERSIONS", "1").split(",") if v.strip()]
FILES = ["model.onnx", "metadata.json"]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def is_valid(version: str, model: bytes, metadata: dict) -> bool:
    return metadata.get("model_version") == version and sha256(model) == metadata.get("sha256")


def already_downloaded(version: str) -> bool:
    folder = MODEL_PATH / version
    if not all((folder / name).exists() for name in FILES):
        return False
    metadata = json.loads((folder / "metadata.json").read_text())
    return is_valid(version, (folder / "model.onnx").read_bytes(), metadata)


def download(url: str) -> bytes:
    print(f"downloading {url}", flush=True)
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def main() -> int:
    downloaded = {}
    for version in MODEL_VERSIONS:
        if already_downloaded(version):
            print(f"model version {version} already in {MODEL_PATH / version}, skipping", flush=True)
            continue
        files = {name: download(f"{MODEL_URL}/{version}/{name}") for name in FILES}
        metadata = json.loads(files["metadata.json"])
        if not is_valid(version, files["model.onnx"], metadata):
            print(f"model version {version}: checksum or version mismatch", flush=True)
            return 1
        downloaded[version] = files

    for version, files in downloaded.items():
        folder = MODEL_PATH / version
        folder.mkdir(parents=True, exist_ok=True)
        for name in FILES:
            tmp = folder / (name + ".tmp")
            tmp.write_bytes(files[name])
            os.replace(tmp, folder / name)
        print(f"model version {version} saved to {folder}", flush=True)

    if not downloaded:
        print("nothing to do", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
