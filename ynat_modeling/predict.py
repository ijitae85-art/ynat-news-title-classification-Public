"""기존 전처리 방식으로 만든 새 제목의 ID/토큰을 입력받아 예측한다."""
from pathlib import Path
import argparse
import json
from .data import LABELS, add_vocab_arguments, vocab_from_args, load_examples, batches
from .artifacts import load_vectors, load_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_vocab_arguments(parser)
    parser.add_argument("--input", required=True, help="guid와 input_ids 또는 tokens가 있는 JSON/JSONL")
    parser.add_argument("--vectors", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch_size는 양수여야 합니다.")
    vocab = vocab_from_args(args)
    examples = load_examples(args.input, vocab, require_labels=False)
    vectors, _, vector_sha = load_vectors(args.vectors, vocab)
    model, _ = load_checkpoint(args.checkpoint, vectors, vector_sha, vocab.pad_id)
    with Path(args.output).open("x", encoding="utf-8") as stream:
        for chosen, (ids, lengths, _) in batches(examples, args.batch_size, vocab.pad_id):
            probs = model.predict_proba(ids, lengths)
            for row, example in enumerate(chosen):
                prediction = int(probs[row].argmax())
                record = {"guid": example.guid, "model": model.kind, "prediction": prediction,
                          "label_name": LABELS[prediction], "probabilities": probs[row].tolist()}
                if model.kind == "C":
                    record["attention"] = model.last_attention[row, :lengths[row]].tolist()
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
