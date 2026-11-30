"""검증 가능한 입력 연결 정보와 NumPy 아티팩트. pickle은 사용하지 않는다."""
from pathlib import Path
import json
import numpy as np
from .data import sha256_file
from .models import NewsClassifier


def write_json(path, content):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(content, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def write_npz(path, metadata, **arrays):
    # 기존 결과를 덮어쓰지 않는다.
    with Path(path).open("xb") as stream:
        np.savez_compressed(stream, metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)), **arrays)


def load_vectors(path, vocab):
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"].item()))
        vectors = np.array(data["vectors"], dtype=np.float32, copy=True)
    expected = (vocab.sha256, vocab.size, vocab.pad_id, vocab.unk_id)
    actual = tuple(metadata.get(k) for k in ("vocab_sha256", "vocab_size", "pad_id", "unk_id"))
    if actual != expected:
        raise ValueError("CBOW 벡터와 기존 vocab.tsv의 해시/크기/PAD/UNK가 다릅니다.")
    if vectors.ndim != 2 or vectors.shape[0] != vocab.size or not np.isfinite(vectors).all():
        raise ValueError("CBOW 벡터 형상 또는 값이 올바르지 않습니다.")
    return vectors, metadata, sha256_file(path)


def save_checkpoint(path, model, metadata):
    metadata = dict(metadata, kind=model.kind, dim=model.dim, param_count=len(model.params),
                    train_unk=model.train_unk, unk_id=model.unk_id)
    write_npz(path, metadata, **{"p_" + str(i): p for i, p in enumerate(model.params)})


def load_checkpoint(path, vectors, vector_sha256, pad_id):
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"].item()))
        if metadata.get("vectors_sha256") != vector_sha256:
            raise ValueError("학습할 때 사용한 공통 CBOW 벡터 파일과 다릅니다.")
        model = NewsClassifier(metadata["kind"], vectors, pad_id, seed=metadata["settings"]["seed"],
                               unk_id=metadata.get("unk_id"), train_unk=metadata.get("train_unk", False))
        if metadata.get("dim") != model.dim or metadata.get("param_count") != len(model.params):
            raise ValueError("체크포인트 모델 구조가 다릅니다.")
        for i, parameter in enumerate(model.params):
            value = data["p_" + str(i)]
            if value.shape != parameter.shape or not np.isfinite(value).all():
                raise ValueError("체크포인트 매개변수가 올바르지 않습니다.")
            parameter[...] = value
    return model, metadata


def clip_gradients(grads, max_norm):
    norm = float(np.sqrt(sum(float(np.sum(g.astype(np.float64) ** 2)) for g in grads)))
    if not np.isfinite(norm):
        raise FloatingPointError("기울기가 유한하지 않습니다. 학습을 중단합니다.")
    if max_norm <= 0:
        raise ValueError("clip_norm은 양수여야 합니다.")
    if norm > max_norm:
        for grad in grads:
            grad *= max_norm / norm
    return norm
