"""Read and validate the supplied YNAT bundle; this command does not train models."""
from pathlib import Path
import argparse
import json
import numpy as np
from .data import LABELS, load_vocab, load_examples, check_disjoint, sha256_file


def verify_inputs(folder):
    folder = Path(folder)
    vocab = load_vocab(folder / "vocab.tsv", pad_id=0, unk_id=1)
    if vocab.token_to_id.get("[PAD]") != 0 or vocab.token_to_id.get("[UNK]") != 1:
        raise ValueError("This bundle must use [PAD]=0 and [UNK]=1.")
    label_path = folder / "label2id.json"
    label_map = json.loads(label_path.read_text(encoding="utf-8-sig"))
    if label_map != {label: index for index, label in enumerate(LABELS)}:
        raise ValueError("label2id.json does not match the seven classifier labels.")
    if vocab.size != 89434:
        raise ValueError("This supplied bundle is expected to contain 89,434 vocabulary rows.")
    result = {
        "status": "OK",
        "purpose": "input_validation_only",
        "vocab_size": vocab.size,
        "pad_id": vocab.pad_id,
        "unk_id": vocab.unk_id,
        "vocab_sha256": vocab.sha256,
        "label2id_sha256": sha256_file(label_path),
        "splits": {},
    }
    splits = []
    expected_counts = {"train": 41110, "val": 4568, "dev": 9107}
    for split, expected_count in expected_counts.items():
        path = folder / ("ynat_inputs_" + split + ".npz")
        examples = load_examples(path, vocab)
        if len(examples) != expected_count:
            raise ValueError(split + ": row count differs from the supplied bundle description.")
        splits.append(examples)
        with np.load(path, allow_pickle=False) as arrays:
            shape = list(arrays["input_ids"].shape)
        if shape != [expected_count, 16]:
            raise ValueError(split + ": expected the supplied (N, 16) padded input.")
        tokens = sum(len(example.input_ids) for example in examples)
        unknowns = sum(example.input_ids.count(vocab.unk_id) for example in examples)
        summary = {
            "examples": len(examples),
            "input_ids_shape": shape,
            "min_length": min(len(example.input_ids) for example in examples),
            "max_length": max(len(example.input_ids) for example in examples),
            "valid_tokens": tokens,
            "unknown_tokens": unknowns,
            "unknown_token_percent": 100.0 * unknowns / tokens,
            "npz_sha256": sha256_file(path),
        }
        if split in ("train", "val"):
            guid_path = folder / ("split_" + split + "_guids.txt")
            guids = guid_path.read_text(encoding="utf-8-sig").splitlines()
            if len(guids) != len(examples) or len(set(guids)) != len(guids):
                raise ValueError(split + ": GUID list has missing or duplicate entries.")
            if set(guids) != {example.guid for example in examples}:
                raise ValueError(split + ": NPZ GUID membership differs from the supplied split list.")
            summary["split_guid_membership"] = "OK"
            summary["split_guids_sha256"] = sha256_file(guid_path)
        result["splits"][split] = summary
    check_disjoint(*splits)
    result["cross_split_guid_overlap"] = 0
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, help="Folder containing vocab.tsv and the three supplied NPZ files.")
    args = parser.parse_args()
    print(json.dumps(verify_inputs(args.input_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
