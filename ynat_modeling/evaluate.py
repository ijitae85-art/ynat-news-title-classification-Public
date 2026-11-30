"""모델 선택을 마친 뒤 보류한 공식 Dev에서 최종 평가한다."""
from pathlib import Path
import argparse
import time
from .data import add_vocab_arguments, vocab_from_args, load_examples, check_disjoint, sha256_file
from .models import evaluate_model
from .artifacts import load_vectors, load_checkpoint, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_vocab_arguments(parser)
    parser.add_argument("--train", required=True, help="체크포인트 입력 해시와 분할 중복 확인용")
    parser.add_argument("--valid", required=True, help="내부 검증 분할")
    parser.add_argument("--test", required=True, help="최종 평가용으로 보류한 공식 Dev")
    parser.add_argument("--vectors", required=True)
    parser.add_argument("--checkpoints", required=True, nargs="+")
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch_size는 양수여야 합니다.")
    if Path(args.output).exists():
        raise FileExistsError("기존 평가 결과를 덮어쓸 수 없습니다.")
    vocab = vocab_from_args(args)
    train, valid, test = [load_examples(path, vocab) for path in (args.train, args.valid, args.test)]
    check_disjoint(train, valid, test)
    vectors, _, vector_sha = load_vectors(args.vectors, vocab)
    hashes = {"train_sha256": sha256_file(args.train), "valid_sha256": sha256_file(args.valid),
              "test_sha256": sha256_file(args.test)}
    results, seen = [], set()
    for checkpoint in args.checkpoints:
        model, metadata = load_checkpoint(checkpoint, vectors, vector_sha, vocab.pad_id)
        if model.kind in seen:
            raise ValueError("같은 종류의 모델이 중복되었습니다.")
        seen.add(model.kind)
        if any(metadata.get(key) != hashes[key] for key in ("train_sha256", "valid_sha256")):
            raise ValueError("체크포인트의 학습/내부 검증 입력과 현재 파일이 다릅니다.")
        started = time.perf_counter()
        metrics = evaluate_model(model, test, args.batch_size, vocab.pad_id)
        results.append({"model": model.kind, "checkpoint_sha256": sha256_file(checkpoint),
                        "best_epoch": metadata["best_epoch"], **metrics,
                        "evaluation_seconds": time.perf_counter() - started})
    write_json(args.output, {"split": "held_out_official_dev", **hashes,
                            "vocab_sha256": vocab.sha256, "vectors_sha256": vector_sha,
                            "results": results})


if __name__ == "__main__":
    main()
