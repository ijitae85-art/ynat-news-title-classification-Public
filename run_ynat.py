"""VS Code에서 이 파일을 열고 'Python 파일 실행'으로 YNAT 작업을 진행합니다."""
from datetime import datetime
from pathlib import Path
import json
import subprocess
import sys
import time

import numpy as np

# 지금은 이 값을 그대로 두고 소량 학습부터 확인합니다.
MODE = "smoke"  # "smoke": 동작 확인, "train": 전체 학습, "evaluate": 최종 평가

# 최종 평가 때만 완료된 전체 학습 폴더를 지정합니다.
# 예: "output/ynat_train_20261107_210000_123456"
EVALUATION_RUN = ""

# 전체 학습의 시작 설정입니다. smoke에서는 에포크를 각각 1로 제한합니다.
VECTOR_DIM = 100
CBOW_EPOCHS = 5
MODEL_EPOCHS = 20

ROOT = Path(__file__).resolve().parent
INPUT_DIR = ROOT / "YNAT_전처리_확인자료" / "outputs"

if not (ROOT / "ynat_modeling").is_dir():
    raise SystemExit("run_ynat.py를 ynat_modeling 폴더와 나란히 저장하세요.")

from ynat_modeling.data import load_vocab, load_examples, collate, sha256_file
from ynat_modeling.artifacts import write_json, load_vectors, load_checkpoint
from ynat_modeling.verify_inputs import verify_inputs


def run_module(module, arguments, steps):
    """선택한 Python으로 기존 학습 코드를 실행하고 실패하면 중단합니다."""
    command = [sys.executable, "-u", "-m", module, *map(str, arguments)]
    print("\nRUN:", module, flush=True)
    started = time.perf_counter()
    completed = subprocess.run(command, cwd=ROOT, check=False)
    steps.append({"module": module, "arguments": list(map(str, arguments)),
                  "returncode": completed.returncode,
                  "seconds": time.perf_counter() - started})
    if completed.returncode:
        raise subprocess.CalledProcessError(completed.returncode, command)


def prepare_smoke_inputs(run_dir):
    """원본 train/val의 앞부분만 복사합니다. 원본 사전과 입력은 변경하지 않습니다."""
    selected = {}
    for split, count in (("train", 128), ("val", 64)):
        with np.load(INPUT_DIR / ("ynat_inputs_" + split + ".npz"), allow_pickle=False) as source:
            selected[split] = {key: source[key][:count].copy() for key in source.files}
        if len(selected[split]["guid"]) != count:
            raise ValueError("소량 학습에 필요한 예제 수가 부족합니다.")
    for split, arrays in selected.items():
        with (run_dir / (split + ".npz")).open("xb") as stream:
            np.savez_compressed(stream, **arrays)
    return run_dir / "train.npz", run_dir / "val.npz"


def check_saved_models(run_dir, valid_path):
    """저장된 A/B/C를 다시 읽고 실제 입력에서 유한한 확률을 반환하는지 확인합니다."""
    vocab = load_vocab(INPUT_DIR / "vocab.tsv", pad_id=0, unk_id=1)
    vectors, _, vector_sha = load_vectors(run_dir / "cbow" / "cbow_vectors.npz", vocab)
    examples = load_examples(valid_path, vocab)[:32]
    ids, lengths, _ = collate(examples, vocab.pad_id)
    checked = []
    for kind in ("A", "B", "C"):
        model, _ = load_checkpoint(run_dir / "models" / (kind + ".npz"),
                                   vectors, vector_sha, vocab.pad_id)
        probabilities = model.predict_proba(ids, lengths)
        if probabilities.shape != (len(examples), 7) or not np.isfinite(probabilities).all():
            raise ValueError(kind + ": 저장한 모델의 예측 형상이나 값이 잘못되었습니다.")
        if np.any((probabilities < 0) | (probabilities > 1)) or not np.allclose(
                probabilities.sum(axis=1), 1.0, atol=1e-5):
            raise ValueError(kind + ": 저장한 모델의 예측 확률을 확인하세요.")
        checked.append(kind)
    return {"models": checked, "examples_per_model": len(examples),
            "finite_probabilities": True, "probability_sums": "OK"}


def train(run_dir, vocab_arguments, steps):
    if MODE == "smoke":
        train_path, valid_path = prepare_smoke_inputs(run_dir)
        cbow_epochs, model_epochs = 1, 1
        cbow_batch, model_batch = 32, 32
    else:
        train_path = INPUT_DIR / "ynat_inputs_train.npz"
        valid_path = INPUT_DIR / "ynat_inputs_val.npz"
        cbow_epochs, model_epochs = CBOW_EPOCHS, MODEL_EPOCHS
        cbow_batch, model_batch = 128, 64

    run_module("ynat_modeling.train_cbow", [
        *vocab_arguments, "--train", train_path, "--out-dir", run_dir / "cbow",
        "--dim", VECTOR_DIM, "--epochs", cbow_epochs, "--batch-size", cbow_batch,
    ], steps)
    run_module("ynat_modeling.train_models", [
        *vocab_arguments, "--train", train_path, "--valid", valid_path,
        "--vectors", run_dir / "cbow" / "cbow_vectors.npz",
        "--out-dir", run_dir / "models", "--epochs", model_epochs,
        "--batch-size", model_batch,
    ], steps)
    return check_saved_models(run_dir, valid_path)


def evaluate(vocab_arguments):
    """전체 학습 성공 기록이 있는 지정 폴더만 공식 Dev로 평가합니다."""
    if not EVALUATION_RUN.strip():
        raise ValueError("EVALUATION_RUN에 완료된 전체 학습 폴더를 지정하세요.")
    run_dir = Path(EVALUATION_RUN)
    if not run_dir.is_absolute():
        run_dir = ROOT / run_dir
    result = json.loads((run_dir / "workflow_result.json").read_text(encoding="utf-8"))
    if result.get("status") != "OK" or result.get("mode") != "train":
        raise ValueError("정상 완료된 전체 학습 결과만 최종 평가할 수 있습니다.")
    verification = json.loads((run_dir / "input_verification.json").read_text(encoding="utf-8"))
    if sha256_file(INPUT_DIR / "vocab.tsv") != verification["vocab_sha256"]:
        raise ValueError("학습 시 검사한 어휘 사전과 현재 파일이 다릅니다.")
    for split in ("train", "val", "dev"):
        if sha256_file(INPUT_DIR / ("ynat_inputs_" + split + ".npz")) != verification["splits"][split]["npz_sha256"]:
            raise ValueError(split + ": 학습 시 검사한 입력과 현재 파일이 다릅니다.")
    steps = []
    run_module("ynat_modeling.evaluate", [
        *vocab_arguments,
        "--train", INPUT_DIR / "ynat_inputs_train.npz",
        "--valid", INPUT_DIR / "ynat_inputs_val.npz",
        "--test", INPUT_DIR / "ynat_inputs_dev.npz",
        "--vectors", run_dir / "cbow" / "cbow_vectors.npz",
        "--checkpoints", *[run_dir / "models" / (kind + ".npz") for kind in ("A", "B", "C")],
        "--output", run_dir / "final_metrics.json",
    ], steps)
    write_json(run_dir / "evaluation_execution.json", {"status": "OK", "steps": steps})
    print("\nEVALUATION_OK:", run_dir / "final_metrics.json", flush=True)


def main():
    if MODE not in {"smoke", "train", "evaluate"}:
        raise ValueError('MODE는 "smoke", "train", "evaluate" 중 하나여야 합니다.')
    vocab_arguments = ["--vocab", INPUT_DIR / "vocab.tsv", "--pad-id", "0", "--unk-id", "1"]
    print("Python:", sys.executable, flush=True)
    print("MODE:", MODE, flush=True)
    if MODE == "evaluate":
        evaluate(vocab_arguments)
        return

    print("입력 자료 검사 중...", flush=True)
    verification = verify_inputs(INPUT_DIR)
    run_dir = ROOT / "output" / ("ynat_" + MODE + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    run_dir.mkdir(parents=True, exist_ok=False)
    write_json(run_dir / "input_verification.json", verification)
    write_json(run_dir / "workflow_manifest.json", {
        "mode": MODE,
        "purpose": "smoke_only" if MODE == "smoke" else "training_with_internal_validation",
        "python": sys.executable, "python_version": sys.version,
        "numpy_version": np.__version__,
        "runner_file": str(Path(__file__).resolve()),
        "input_dir": str(INPUT_DIR),
        "selection": "first_128_train_first_64_val" if MODE == "smoke" else "provided_full_train_val",
        "vector_dim": VECTOR_DIM,
        "cbow_epochs": 1 if MODE == "smoke" else CBOW_EPOCHS,
        "model_epochs": 1 if MODE == "smoke" else MODEL_EPOCHS,
    })
    print("결과 폴더:", run_dir, flush=True)
    if MODE == "smoke":
        print("동작 확인용 학습입니다. 이 성능을 발표 결과로 사용하지 않습니다.", flush=True)
    steps = []
    try:
        reload_check = train(run_dir, vocab_arguments, steps)
    except Exception as error:
        write_json(run_dir / "workflow_result.json", {
            "status": "FAILED", "mode": MODE, "steps": steps,
            "error_type": type(error).__name__, "error": str(error),
        })
        raise
    write_json(run_dir / "workflow_result.json", {
        "status": "OK", "mode": MODE, "steps": steps, "reload_check": reload_check,
    })
    print("\n" + ("SMOKE_OK" if MODE == "smoke" else "TRAINING_OK") + ":", run_dir, flush=True)


if __name__ == "__main__":
    main()
