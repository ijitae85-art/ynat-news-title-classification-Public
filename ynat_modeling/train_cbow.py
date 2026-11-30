"""학습 분할만으로 공통 CBOW 벡터를 만든다. 다운로드/재분할은 하지 않는다."""
from pathlib import Path
import argparse
import time
import numpy as np
from ._textbook import Adam
from .data import add_vocab_arguments, vocab_from_args, load_examples, sha256_file
from .cbow import CBOW, NegativeSampler, make_contexts
from .artifacts import write_npz, write_json, clip_gradients


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_vocab_arguments(parser)
    parser.add_argument("--train", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--dim", type=int, default=100)
    parser.add_argument("--window", type=int, default=2)
    parser.add_argument("--negative-samples", type=int, default=5)
    parser.add_argument("--power", type=float, default=0.75)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--clip-norm", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.dim, args.window, args.negative_samples) < 1 or not all(np.isfinite(v) and v > 0 for v in (args.lr, args.clip_norm, args.power)):
        parser.error("학습 설정은 양수여야 합니다.")
    vocab = vocab_from_args(args)
    examples = load_examples(args.train, vocab)
    contexts, targets = make_contexts(examples, args.window)
    corpus = np.asarray([token for example in examples for token in example.input_ids], dtype=np.int64)
    sampler = NegativeSampler(corpus, vocab.size, vocab.pad_id, args.negative_samples, args.power, args.seed + 1)
    model = CBOW(vocab.size, args.dim, 2 * args.window, sampler, args.seed)
    optimizer, rng = Adam(lr=args.lr), np.random.default_rng(args.seed)
    output = Path(args.out_dir)
    output.mkdir(parents=True, exist_ok=False)
    history, started = [], time.perf_counter()
    for epoch in range(args.epochs):
        order = rng.permutation(len(targets))
        total_loss = 0.0
        for start in range(0, len(order), args.batch_size):
            indices = order[start:start + args.batch_size]
            loss = model.loss(contexts[indices], targets[indices])
            if not np.isfinite(loss):
                raise FloatingPointError("CBOW 손실이 유한하지 않습니다.")
            model.backward()
            clip_gradients(model.grads, args.clip_norm)
            optimizer.update(model.params, model.grads)
            total_loss += loss * len(indices)
        record = {"epoch": epoch + 1, "mean_loss": total_loss / len(targets)}
        history.append(record)
        print(record, flush=True)
    settings = {k: getattr(args, k) for k in ("dim", "window", "negative_samples", "power", "epochs", "batch_size", "lr", "clip_norm", "seed")}
    metadata = {"format_version": 1, "vocab_sha256": vocab.sha256, "vocab_size": vocab.size,
                "pad_id": vocab.pad_id, "unk_id": vocab.unk_id, "train_sha256": sha256_file(args.train),
                "train_examples": len(examples), "context_examples": len(targets),
                "settings": settings, "seconds": time.perf_counter() - started}
    write_npz(output / "cbow_vectors.npz", metadata, vectors=model.W_in)
    write_json(output / "cbow_history.json", {"metadata": metadata, "epochs": history})


if __name__ == "__main__":
    main()
