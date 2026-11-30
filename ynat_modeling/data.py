"""기존 vocab.tsv의 ID를 유지하고 이미 전처리된 입력만 읽는다."""
from dataclasses import dataclass
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

LABELS = ("IT과학", "경제", "사회", "생활문화", "세계", "스포츠", "정치")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class Vocabulary:
    token_to_id: dict
    size: int
    pad_id: int
    unk_id: int
    sha256: str


@dataclass(frozen=True)
class Example:
    guid: str
    input_ids: tuple
    label: object = None


def load_vocab(path, pad_id, unk_id, id_column="id", token_column="token"):
    """열 이름은 전달받은 실제 TSV에 맞춰 지정한다. 재정렬/재번호 부여 금지."""
    mapping, ids = {}, set()
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if not reader.fieldnames or not {id_column, token_column} <= set(reader.fieldnames):
            raise ValueError("vocab.tsv 열 이름을 확인하고 --id-column/--token-column을 지정하세요.")
        for row in reader:
            token, index = row[token_column], int(row[id_column])
            if token is None or token == "" or token in mapping or index in ids or index < 0:
                raise ValueError("어휘 사전에 빈 토큰, 중복 토큰/ID 또는 음수 ID가 있습니다.")
            mapping[token] = index
            ids.add(index)
    if not ids or ids != set(range(len(ids))):
        raise ValueError("기존 ID가 0부터 연속인지 확인하세요. 이 도구는 ID를 재생성하지 않습니다.")
    if pad_id == unk_id or pad_id not in ids or unk_id not in ids:
        raise ValueError("기존 사전의 서로 다른 PAD/UNK ID를 지정하세요.")
    return Vocabulary(mapping, len(ids), pad_id, unk_id, sha256_file(path))


def _npz_records(path):
    """Read the supplied padded arrays without pickle, tokenization or reordering."""
    with np.load(path, allow_pickle=False) as archive:
        required = {"input_ids", "attention_mask", "length", "guid"}
        missing = required - set(archive.files)
        if missing:
            raise ValueError("NPZ is missing arrays: " + ", ".join(sorted(missing)))
        ids = archive["input_ids"]
        mask = archive["attention_mask"]
        lengths = archive["length"]
        guids = archive["guid"]
        labels = archive["label"] if "label" in archive.files else None
        if ids.ndim != 2 or min(ids.shape) < 1 or ids.dtype.kind not in "iu":
            raise ValueError("NPZ input_ids must be a nonempty integer (N, T) array.")
        count, width = ids.shape
        if lengths.shape != (count,) or lengths.dtype.kind not in "iu":
            raise ValueError("NPZ length must be an integer (N,) array.")
        if np.any((lengths < 1) | (lengths > width)):
            raise ValueError("NPZ length is outside the input width.")
        if mask.shape != ids.shape or mask.dtype.kind not in "biu":
            raise ValueError("NPZ attention_mask must match input_ids and be binary.")
        if np.any((mask != 0) & (mask != 1)):
            raise ValueError("NPZ attention_mask contains a value other than 0 or 1.")
        expected_mask = np.arange(width)[None, :] < lengths[:, None]
        if not np.array_equal(mask, expected_mask):
            raise ValueError("NPZ attention_mask and right-padded length disagree.")
        if guids.shape != (count,) or guids.dtype.kind != "U":
            raise ValueError("NPZ guid must be a Unicode (N,) array, not an object array.")
        if labels is not None and (labels.shape != (count,) or labels.dtype.kind not in "iu"):
            raise ValueError("NPZ label must be an integer (N,) array.")
        for row in range(count):
            record = {"guid": str(guids[row]), "input_ids": ids[row].tolist(),
                      "length": int(lengths[row])}
            if labels is not None:
                record["label"] = int(labels[row])
            yield record


def _records(path):
    path = Path(path)
    if path.suffix.lower() == ".npz":
        return _npz_records(path)
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, list):
            raise ValueError("JSON은 레코드 배열이어야 합니다.")
        return data
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_examples(path, vocab, require_labels=True):
    """NPZ 또는 JSON/JSONL의 기존 ID와 guid를 읽는다. 원문을 다시 토큰화하지 않는다."""
    examples, seen = [], set()
    for record in _records(path):
        guid = record.get("guid")
        if not isinstance(guid, str) or not guid or guid in seen:
            raise ValueError("각 레코드에는 중복되지 않는 guid 문자열이 필요합니다.")
        seen.add(guid)
        token_ids = None
        if "tokens" in record:
            tokens = record["tokens"]
            if not isinstance(tokens, list) or any(not isinstance(t, str) for t in tokens):
                raise ValueError("tokens는 기존 전처리에서 만든 문자열 목록이어야 합니다.")
            token_ids = [vocab.token_to_id.get(t, vocab.unk_id) for t in tokens]
        if "input_ids" in record:
            ids = record["input_ids"]
            if not isinstance(ids, list) or any(type(x) is not int for x in ids):
                raise ValueError("input_ids는 정수 ID 목록이어야 합니다.")
            length = record.get("length", len(ids))
            if type(length) is not int or not 1 <= length <= len(ids):
                raise ValueError("length는 실제 단어 수여야 합니다.")
            if any(x != vocab.pad_id for x in ids[length:]):
                raise ValueError("실제 길이 뒤에는 PAD만 허용합니다.")
            ids = ids[:length]
            if token_ids is not None and ids != token_ids:
                raise ValueError("tokens와 input_ids가 기존 어휘 사전과 일치하지 않습니다.")
        elif token_ids is not None:
            ids = token_ids
        else:
            raise ValueError("기존 전처리의 input_ids 또는 tokens가 필요합니다. title 자동 처리는 하지 않습니다.")
        if not ids or any(not 0 <= x < vocab.size or x == vocab.pad_id for x in ids):
            raise ValueError("실제 단어 구간에 PAD, 잘못된 ID 또는 빈 제목이 있습니다.")
        label = record.get("label")
        if (require_labels and label is None) or (label is not None and (type(label) is not int or not 0 <= label < len(LABELS))):
            raise ValueError("label은 기존 YNAT 분류 번호 0~6이어야 합니다.")
        examples.append(Example(guid, tuple(ids), label))
    if not examples:
        raise ValueError("입력 자료가 비어 있습니다.")
    return examples


def check_disjoint(*splits):
    seen = set()
    for examples in splits:
        current = {e.guid for e in examples}
        if seen & current:
            raise ValueError("학습/검증/평가 자료에 같은 guid가 있습니다.")
        seen.update(current)


def collate(examples, pad_id, width=None):
    lengths = np.asarray([len(e.input_ids) for e in examples], dtype=np.int64)
    if not len(lengths):
        raise ValueError("빈 미니배치입니다.")
    width = int(lengths.max()) if width is None else width
    if width < lengths.max():
        raise ValueError("실제 길이보다 짧은 폭을 사용할 수 없습니다.")
    ids = np.full((len(examples), width), pad_id, dtype=np.int64)
    for row, example in enumerate(examples):
        ids[row, :lengths[row]] = example.input_ids
    labels = None if any(e.label is None for e in examples) else np.asarray([e.label for e in examples], dtype=np.int64)
    return ids, lengths, labels


def batches(examples, batch_size, pad_id, order=None):
    if batch_size < 1:
        raise ValueError("batch_size는 양수여야 합니다.")
    order = np.arange(len(examples)) if order is None else order
    for start in range(0, len(order), batch_size):
        chosen = [examples[int(i)] for i in order[start:start + batch_size]]
        yield chosen, collate(chosen, pad_id)


def classification_metrics(labels, predictions):
    labels, predictions = np.asarray(labels), np.asarray(predictions)
    if labels.shape != predictions.shape or labels.ndim != 1 or not len(labels):
        raise ValueError("정답과 예측은 같은 길이의 1차원 배열이어야 합니다.")
    if not np.issubdtype(labels.dtype, np.integer) or not np.issubdtype(predictions.dtype, np.integer):
        raise ValueError("정답과 예측은 정수 분류 번호여야 합니다.")
    if np.any((labels < 0) | (labels >= 7) | (predictions < 0) | (predictions >= 7)):
        raise ValueError("분류 번호는 0~6이어야 합니다.")
    matrix = np.zeros((7, 7), dtype=np.int64)
    np.add.at(matrix, (labels, predictions), 1)
    tp = np.diag(matrix).astype(float)
    precision = np.divide(tp, matrix.sum(0), out=np.zeros(7), where=matrix.sum(0) != 0)
    recall = np.divide(tp, matrix.sum(1), out=np.zeros(7), where=matrix.sum(1) != 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(7), where=precision + recall != 0)
    return {"accuracy": float(tp.sum() / len(labels)), "macro_f1": float(f1.mean()),
            "labels": list(LABELS), "precision": precision.tolist(), "recall": recall.tolist(),
            "f1": f1.tolist(), "support": matrix.sum(1).tolist(),
            "confusion_matrix": matrix.tolist(), "count": len(labels)}


def add_vocab_arguments(parser):
    parser.add_argument("--vocab", required=True)
    parser.add_argument("--pad-id", required=True, type=int)
    parser.add_argument("--unk-id", required=True, type=int)
    parser.add_argument("--id-column", default="id")
    parser.add_argument("--token-column", default="token")


def vocab_from_args(args):
    return load_vocab(args.vocab, args.pad_id, args.unk_id, args.id_column, args.token_column)
