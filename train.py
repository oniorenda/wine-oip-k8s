import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ARTIFACTS = Path("artifacts")
MODEL_NAME = "wine"
SPLIT_SEED = 42
MODEL_SEED = 17
ALPHA_BY_VERSION = {"1": 1.0, "2": 10.0}


def get_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return "unknown"


def build_onnx(scaler, clf):
    mean = scaler.mean_.astype(np.float32).reshape(1, -1)
    std = scaler.scale_.astype(np.float32).reshape(1, -1)
    w = clf.coef_.T.astype(np.float32)
    b = clf.intercept_.astype(np.float32).reshape(1, -1)

    inits = [
        numpy_helper.from_array(mean, "mean"),
        numpy_helper.from_array(std, "std"),
        numpy_helper.from_array(np.array(-100.0, dtype=np.float32), "clip_min"),
        numpy_helper.from_array(np.array(100.0, dtype=np.float32), "clip_max"),
        numpy_helper.from_array(w, "W"),
        numpy_helper.from_array(b, "b"),
    ]
    nodes = [
        helper.make_node("Sub", ["input", "mean"], ["centered"]),
        helper.make_node("Div", ["centered", "std"], ["scaled"]),
        helper.make_node("Clip", ["scaled", "clip_min", "clip_max"], ["clipped"]),
        helper.make_node("MatMul", ["clipped", "W"], ["logits_raw"]),
        helper.make_node("Add", ["logits_raw", "b"], ["logits"]),
        helper.make_node("Softmax", ["logits"], ["probabilities"], axis=1),
        helper.make_node("ArgMax", ["probabilities"], ["label"], axis=1, keepdims=0),
    ]
    graph = helper.make_graph(
        nodes,
        "wine_logreg",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["N", w.shape[0]])],
        [
            helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, ["N", 3]),
            helper.make_tensor_value_info("label", TensorProto.INT64, ["N"]),
        ],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model


def main():
    version = sys.argv[1] if len(sys.argv) > 1 else "1"
    alpha = ALPHA_BY_VERSION[version]
    out_dir = ARTIFACTS / version

    data = load_wine()
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SPLIT_SEED, stratify=y
    )

    pipeline = make_pipeline(StandardScaler(), LogisticRegression(alpha=alpha, random_state=MODEL_SEED, max_iter=1000))
    pipeline.fit(X_train, y_train)
    acc = accuracy_score(y_test, pipeline.predict(X_test))
    print(f"version {version}, alpha {alpha}, test accuracy: {acc:.4f}")

    model = build_onnx(pipeline[0], pipeline[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "model.onnx"
    onnx.save(model, model_path)

    sess = ReferenceEvaluator(model)
    probs_onnx = sess.run(["probabilities"], {"input": X_test.astype(np.float32)})[0]
    probs_skl = pipeline.predict_proba(X_test)
    max_diff = float(np.abs(probs_onnx - probs_skl).max())
    print(f"max diff sklearn vs onnx: {max_diff:.2e}")
    assert max_diff < 1e-4

    sample = X_test[:3].astype(np.float32)
    sample_probs = sess.run(["probabilities"], {"input": sample})[0]
    control = {
        "request": {
            "inputs": [
                {"name": "input", "shape": list(sample.shape), "datatype": "FP32", "data": sample.flatten().tolist()}
            ]
        },
        "expected_probabilities": sample_probs.flatten().tolist(),
        "expected_labels": sample_probs.argmax(axis=1).tolist(),
    }
    (out_dir / "control_example.json").write_text(json.dumps(control, indent=2))

    sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    metadata = {
        "model_name": MODEL_NAME,
        "model_version": version,
        "features": list(data.feature_names),
        "classes": data.target_names.tolist(),
        "sha256": sha,
        "split_seed": SPLIT_SEED,
        "model_seed": MODEL_SEED,
        "alpha": alpha,
        "test_accuracy": round(acc, 4),
        "code_commit": get_commit(),
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"saved {model_path}, sha256={sha}")


if __name__ == "__main__":
    main()
