"""제목 경계를 넘지 않는 CBOW와 명시적 어휘 크기를 사용하는 Negative Sampling."""
import numpy as np


def make_contexts(examples, window_size):
    if window_size < 1:
        raise ValueError("window_size는 양수여야 합니다.")
    contexts, targets = [], []
    for example in examples:
        ids = example.input_ids
        for center in range(window_size, len(ids) - window_size):
            contexts.append(ids[center-window_size:center] + ids[center+1:center+window_size+1])
            targets.append(ids[center])
    if not targets:
        raise ValueError("문맥 윈도보다 제목들이 짧습니다. window_size와 전처리 결과를 확인하세요.")
    return np.asarray(contexts, dtype=np.int64), np.asarray(targets, dtype=np.int64)


class NegativeSampler:
    def __init__(self, corpus, vocab_size, pad_id, sample_size=5, power=0.75, seed=42):
        corpus = np.asarray(corpus)
        if corpus.ndim != 1 or not np.issubdtype(corpus.dtype, np.integer) or not len(corpus):
            raise ValueError("학습 말뭉치는 비어 있지 않은 단어 ID 배열이어야 합니다.")
        if np.any(corpus < 0) or np.any(corpus >= vocab_size) or np.any(corpus == pad_id):
            raise ValueError("말뭉치에는 유효한 실제 단어 ID만 넣으세요.")
        if sample_size < 1 or power <= 0:
            raise ValueError("sample_size와 power는 양수여야 합니다.")
        # PAD/UNK처럼 빈도 0인 ID가 있어도 기존 번호를 유지한다.
        counts = np.bincount(corpus, minlength=vocab_size).astype(np.float64)
        counts[pad_id] = 0
        probabilities = counts ** power
        self.probabilities = probabilities / probabilities.sum()
        self.sample_size, self.pad_id = sample_size, pad_id
        if np.count_nonzero(probabilities) < sample_size + 1:
            raise ValueError("정답을 제외하고 뽑을 단어가 부족합니다. negative_samples를 줄이세요.")
        self.rng = np.random.default_rng(seed)

    def sample(self, targets):
        result = np.empty((len(targets), self.sample_size), dtype=np.int64)
        for row, target in enumerate(targets):
            probabilities = self.probabilities.copy()
            probabilities[int(target)] = 0
            probabilities /= probabilities.sum()
            result[row] = self.rng.choice(len(probabilities), self.sample_size, replace=False, p=probabilities)
        return result


class CBOW:
    """원핫 없이 행을 조회하고, 정답 1개와 부정 후보 K개의 이진 손실을 합한다."""
    def __init__(self, vocab_size, dim, context_count, sampler, seed=42, dtype=np.float32):
        if dim < 1 or context_count < 1:
            raise ValueError("벡터 차원과 문맥 수는 양수여야 합니다.")
        rng = np.random.default_rng(seed)
        self.W_in = (0.01 * rng.standard_normal((vocab_size, dim))).astype(dtype)
        self.W_out = (0.01 * rng.standard_normal((vocab_size, dim))).astype(dtype)
        self.W_in[sampler.pad_id] = 0
        self.W_out[sampler.pad_id] = 0
        self.params = [self.W_in, self.W_out]
        self.grads = [np.zeros_like(self.W_in), np.zeros_like(self.W_out)]
        self.context_count, self.sampler = context_count, sampler
        self.cache = None

    def loss(self, contexts, targets, negative_ids=None):
        contexts, targets = np.asarray(contexts), np.asarray(targets)
        if contexts.ndim != 2 or contexts.shape[1] != self.context_count or targets.shape != (len(contexts),) or not len(contexts):
            raise ValueError("contexts/target 형상이 올바르지 않습니다.")
        for values in (contexts, targets):
            if not np.issubdtype(values.dtype, np.integer) or np.any(values < 0) or np.any(values >= len(self.W_in)) or np.any(values == self.sampler.pad_id):
                raise ValueError("문맥과 정답에는 유효한 단어 ID를 넣으세요.")
        negative_ids = self.sampler.sample(targets) if negative_ids is None else np.asarray(negative_ids)
        if negative_ids.shape != (len(targets), self.sampler.sample_size) or not np.issubdtype(negative_ids.dtype, np.integer):
            raise ValueError("부정 후보 ID 형상이 올바르지 않습니다.")
        if np.any(negative_ids < 0) or np.any(negative_ids >= len(self.W_in)) or np.any(negative_ids == self.sampler.pad_id) or np.any(negative_ids == targets[:, None]):
            raise ValueError("부정 후보에는 PAD나 현재 정답을 넣을 수 없습니다.")
        # 각 위치의 벡터 조회 → 문맥 평균 → 선택한 후보의 내적 점수
        h = self.W_in[contexts].mean(axis=1)
        candidates = np.concatenate((targets[:, None], negative_ids), axis=1)
        output_vectors = self.W_out[candidates]
        scores = np.sum(output_vectors * h[:, None, :], axis=2)
        labels = np.zeros_like(scores)
        labels[:, 0] = 1
        probabilities = np.exp(-np.logaddexp(0, -scores))
        self.cache = (contexts, h, candidates, output_vectors, probabilities, labels)
        # 후보별 BCE를 합하고 미니배치 예제 수로 평균한다.
        return float(np.sum(np.logaddexp(0, scores) - labels * scores) / len(targets))

    def backward(self):
        if self.cache is None:
            raise RuntimeError("loss를 먼저 계산하세요.")
        contexts, h, candidates, output_vectors, probabilities, labels = self.cache
        dscores = (probabilities - labels) / len(contexts)
        dW_in, dW_out = self.grads
        dW_in.fill(0)
        dW_out.fill(0)
        np.add.at(dW_out, candidates, dscores[:, :, None] * h[:, None, :])
        dh = np.sum(dscores[:, :, None] * output_vectors, axis=1)
        # 반복 ID는 같은 행에 기울기를 합산한다. 임의로 다시 평균하지 않는다.
        dcontext = np.broadcast_to(dh[:, None, :] / self.context_count,
                                  (len(contexts), self.context_count, h.shape[1]))
        np.add.at(dW_in, contexts, dcontext)
