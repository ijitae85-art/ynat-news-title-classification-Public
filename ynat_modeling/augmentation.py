"""Train-time word dropout on copies; original IDs, masks and labels are preserved."""
import numpy as np


def replace_with_unk(ids, lengths, unk_id, probability, rng):
    ids, lengths = np.asarray(ids), np.asarray(lengths)
    if ids.ndim != 2 or lengths.shape != (len(ids),) or not len(ids):
        raise ValueError("ID와 길이 형상이 올바르지 않습니다.")
    if ids.dtype.kind not in "iu" or lengths.dtype.kind not in "iu":
        raise ValueError("ID와 길이는 정수여야 합니다.")
    if np.any(lengths < 1) or np.any(lengths > ids.shape[1]):
        raise ValueError("실제 길이가 입력 범위를 벗어났습니다.")
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("가림 확률은 0~1이어야 합니다.")
    if not isinstance(unk_id, (int, np.integer)) or unk_id < 0:
        raise ValueError("UNK ID는 음이 아닌 정수여야 합니다.")
    result = ids.copy()
    if probability:
        valid = np.arange(ids.shape[1])[None, :] < lengths[:, None]
        replace = valid & (rng.random(ids.shape) < probability)
        result[replace] = unk_id
    return result
