"""같은 입력·벡터·분류기·학습 설정으로 A/B/C를 학습하고 내부 검증 Macro-F1로 선택한다."""
from pathlib import Path
import argparse
import time
import numpy as np
from ._textbook import Adam
from .data import add_vocab_arguments, vocab_from_args, load_examples, check_disjoint, batches, sha256_file
from .models import NewsClassifier, evaluate_model
from .artifacts import load_vectors, save_checkpoint, write_json, clip_gradients
from .augmentation import replace_with_unk


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_vocab_arguments(parser)
    parser.add_argument("--train", required=True)
    parser.add_argument("--valid", required=True, help="공식 Train에서 분리한 내부 검증 자료")
    parser.add_argument("--vectors", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--models", nargs="+", choices=("A", "B", "C"), default=["A", "B", "C"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--clip-norm", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--word-dropout", type=float, default=0.0, help="학습 배치의 실제 단어를 UNK로 가리는 확률")
    parser.add_argument("--train-unk", action="store_true", help="공통 CBOW를 유지하면서 별도 UNK 벡터만 학습")
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size) < 1 or not all(np.isfinite(v) and v > 0 for v in (args.lr, args.clip_norm)):
        parser.error("학습 설정은 양수여야 합니다.")
    if not np.isfinite(args.word_dropout) or not 0 <= args.word_dropout < 1:
        parser.error("word-dropout은 0 이상 1 미만이어야 합니다.")
    if len(set(args.models)) != len(args.models):
        parser.error("같은 모델을 중복 지정할 수 없습니다.")
    vocab = vocab_from_args(args)
    train, valid = load_examples(args.train, vocab), load_examples(args.valid, vocab)
    check_disjoint(train, valid)
    vectors, vector_metadata, vector_sha = load_vectors(args.vectors, vocab)
    train_sha, valid_sha = sha256_file(args.train), sha256_file(args.valid)
    if vector_metadata.get("train_sha256") != train_sha:
        raise ValueError("공통 벡터를 만든 학습 파일과 분류 학습 파일이 다릅니다.")
    output = Path(args.out_dir)
    output.mkdir(parents=True, exist_ok=False)
    settings = {key: getattr(args, key) for key in ("epochs", "patience", "batch_size", "lr", "clip_norm", "seed", "word_dropout", "train_unk")}
    manifest = {"format_version": 1, "vocab_sha256": vocab.sha256, "vectors_sha256": vector_sha,
                "train_sha256": train_sha, "valid_sha256": valid_sha,
                "train_count": len(train), "valid_count": len(valid),
                "embedding_policy": "frozen_known_trainable_unk" if args.train_unk else "frozen", "selection_metric": "internal_valid_macro_f1",
                "settings": settings, "models": args.models}
    write_json(output / "run_manifest.json", manifest)
    summaries = []
    for kind in args.models:
        model = NewsClassifier(kind, vectors, vocab.pad_id, seed=args.seed,
                               unk_id=vocab.unk_id, train_unk=args.train_unk)
        optimizer = Adam(lr=args.lr)
        # 각 모델에 같은 에포크별 순서와 같은 분류기 초기화를 적용한다.
        rng = np.random.default_rng(args.seed)
        augmentation_rng = np.random.default_rng(args.seed + 2)
        history, best_params, best_record = [], None, None
        best_f1, stale, started = -np.inf, 0, time.perf_counter()
        for epoch in range(args.epochs):
            total_loss = 0.0
            for chosen, (ids, lengths, target) in batches(train, args.batch_size, vocab.pad_id, rng.permutation(len(train))):
                if args.word_dropout:
                    ids = replace_with_unk(ids, lengths, vocab.unk_id, args.word_dropout, augmentation_rng)
                loss = model.loss(ids, lengths, target)
                if not np.isfinite(loss):
                    raise FloatingPointError("분류 손실이 유한하지 않습니다.")
                model.backward()
                clip_gradients(model.grads, args.clip_norm)
                optimizer.update(model.params, model.grads)
                total_loss += loss * len(chosen)
            metrics = evaluate_model(model, valid, args.batch_size, vocab.pad_id)
            record = {"epoch": epoch + 1, "train_loss": total_loss / len(train),
                      "valid_accuracy": metrics["accuracy"], "valid_macro_f1": metrics["macro_f1"]}
            history.append(record)
            print(kind, record, flush=True)
            if metrics["macro_f1"] > best_f1:
                best_f1, stale = metrics["macro_f1"], 0
                best_params = [parameter.copy() for parameter in model.params]
                best_record = dict(record)
            else:
                stale += 1
            if stale >= args.patience:
                break
        for parameter, best in zip(model.params, best_params):
            parameter[...] = best
        metadata = dict(manifest, kind=kind, best_epoch=best_record["epoch"],
                        best_valid_macro_f1=best_f1, training_seconds=time.perf_counter() - started,
                        trainable_parameters=sum(p.size for p in model.params))
        save_checkpoint(output / (kind + ".npz"), model, metadata)
        write_json(output / (kind + "_history.json"), {"metadata": metadata, "epochs": history})
        summaries.append({"model": kind, **best_record, "training_seconds": metadata["training_seconds"],
                          "trainable_parameters": metadata["trainable_parameters"]})
    write_json(output / "validation_comparison.json", summaries)


if __name__ == "__main__":
    main()
