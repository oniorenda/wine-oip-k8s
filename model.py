import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator

INPUT_NAME = "input"
INPUT_DATATYPE = "FP32"
N_FEATURES = 13
OUTPUTS = {
    "probabilities": {"datatype": "FP32", "shape": [-1, 3]},
    "label": {"datatype": "INT64", "shape": [-1]},
}


@dataclass
class ModelBundle:
    name: str
    version: str
    metadata: dict
    session: ReferenceEvaluator

    def predict(self, x: np.ndarray) -> dict:
        with np.errstate(over="ignore"):
            probs, labels = self.session.run(["probabilities", "label"], {INPUT_NAME: x})
        return {"probabilities": probs, "label": labels}


def load_bundle(model_path: str, version: str, name: str | None = None) -> ModelBundle:
    artifact_dir = Path(model_path) / version
    if not (artifact_dir / "metadata.json").exists():
        raise RuntimeError(f"no model in {artifact_dir}")
    metadata = json.loads((artifact_dir / "metadata.json").read_text())
    if metadata["model_version"] != version:
        raise RuntimeError(f"{artifact_dir} contains model version {metadata['model_version']}, expected {version}")
    model_bytes = (artifact_dir / "model.onnx").read_bytes()

    sha = hashlib.sha256(model_bytes).hexdigest()
    if sha != metadata["sha256"]:
        raise RuntimeError(f"model.onnx checksum mismatch: {sha} != {metadata['sha256']}")

    model = onnx.load_from_string(model_bytes)
    onnx.checker.check_model(model)
    session = ReferenceEvaluator(model)
    return ModelBundle(
        name=name or metadata["model_name"],
        version=version,
        metadata=metadata,
        session=session,
    )


def warmup(bundle: ModelBundle) -> None:
    x = np.array([[14.23, 1.71, 2.43, 15.6, 127.0, 2.8, 3.06, 0.28, 2.29, 5.64, 1.04, 3.92, 1065.0]], dtype=np.float32)
    out = bundle.predict(x)
    if out["probabilities"].shape != (1, 3) or not np.isfinite(out["probabilities"]).all():
        raise RuntimeError("warmup prediction failed")
