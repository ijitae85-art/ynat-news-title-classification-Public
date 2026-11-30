"""공통 CBOW 벡터를 고정하고 문장 표현 방식만 바꾼 A/B/C 분류기."""
import numpy as np
from ._textbook import TimeLSTM


def attention_forward(states, lengths):
    """마지막 유효 상태를 질의로 사용하고 PAD 위치를 Softmax에서 제외한다."""
    n, steps, _ = states.shape
    mask = np.arange(steps)[None, :] < lengths[:, None]
    query = states[np.arange(n), lengths - 1]
    scores = np.sum(states * query[:, None, :], axis=2)
    scores = np.where(mask, scores, -np.inf)
    scores -= scores.max(axis=1, keepdims=True)
    weights = np.exp(scores)
    weights /= weights.sum(axis=1, keepdims=True)
    context = np.sum(states * weights[:, :, None], axis=1)
    return context, weights, (states, query, weights, mask, lengths)


def attention_backward(dcontext, cache):
    states, query, weights, mask, lengths = cache
    # 가중합의 상태 경로와 가중치 경로를 모두 미분한다.
    dstates = weights[:, :, None] * dcontext[:, None, :]
    dweights = np.sum(states * dcontext[:, None, :], axis=2)
    dscores = weights * (dweights - np.sum(weights * dweights, axis=1, keepdims=True))
    dscores = np.where(mask, dscores, 0.0)
    dstates += dscores[:, :, None] * query[:, None, :]
    dquery = np.sum(dscores[:, :, None] * states, axis=1)
    # 질의도 같은 LSTM 상태에서 선택했으므로 해당 위치에 기울기를 더한다.
    dstates[np.arange(len(lengths)), lengths - 1] += dquery
    return dstates


class NewsClassifier:
    def __init__(self, kind, vectors, pad_id, seed=42, unk_id=None, train_unk=False):
        if kind not in ("A", "B", "C"):
            raise ValueError("모델은 A/B/C 중 하나여야 합니다.")
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or min(vectors.shape) < 1 or not np.isfinite(vectors).all():
            raise ValueError("단어 벡터는 유한한 V×D 행렬이어야 합니다.")
        if not 0 <= pad_id < len(vectors):
            raise ValueError("PAD ID가 벡터 범위를 벗어났습니다.")
        self.kind, self.pad_id = kind, pad_id
        self.vectors = vectors.view()
        self.vectors.setflags(write=False)
        self.dim = vectors.shape[1]
        # 모든 모델에서 같은 초기 분류기와 구조를 사용한다.
        head_rng = np.random.default_rng(seed)
        self.W1 = (head_rng.standard_normal((self.dim, self.dim)) / np.sqrt(self.dim)).astype("f")
        self.b1 = np.zeros(self.dim, dtype="f")
        self.W2 = (head_rng.standard_normal((self.dim, 7)) / np.sqrt(self.dim)).astype("f")
        self.b2 = np.zeros(7, dtype="f")
        self.head_params = [self.W1, self.b1, self.W2, self.b2]
        self.head_grads = [np.zeros_like(p) for p in self.head_params]
        self.encoder = None
        if kind != "A":
            rng = np.random.default_rng(seed + 1)
            Wx = (rng.standard_normal((self.dim, 4 * self.dim)) / np.sqrt(self.dim)).astype("f")
            Wh = (rng.standard_normal((self.dim, 4 * self.dim)) / np.sqrt(self.dim)).astype("f")
            bias = np.zeros(4 * self.dim, dtype="f")
            self.encoder = TimeLSTM(Wx, Wh, bias, stateful=False)
        self.params = ([] if self.encoder is None else self.encoder.params) + self.head_params
        self.grads = ([] if self.encoder is None else self.encoder.grads) + self.head_grads
        self.unk_id, self.train_unk = unk_id, bool(train_unk)
        self.unk_vector = self.unk_grad = None
        if self.train_unk:
            if unk_id is None or not 0 <= unk_id < len(vectors) or unk_id == pad_id:
                raise ValueError("학습 가능한 UNK에는 PAD와 다른 유효한 ID가 필요합니다.")
            self.unk_vector = vectors[unk_id].copy()
            self.unk_grad = np.zeros_like(self.unk_vector)
            self.params.append(self.unk_vector)
            self.grads.append(self.unk_grad)
        self.last_attention = None
        self._loss_cache = None

    def _validate(self, ids, lengths):
        ids, lengths = np.asarray(ids), np.asarray(lengths)
        if ids.ndim != 2 or not len(ids) or lengths.shape != (len(ids),):
            raise ValueError("ID는 N×T, 길이는 N 형상이어야 합니다.")
        if not np.issubdtype(ids.dtype, np.integer) or not np.issubdtype(lengths.dtype, np.integer):
            raise ValueError("ID와 길이는 정수 배열이어야 합니다.")
        if np.any(lengths < 1) or np.any(lengths > ids.shape[1]):
            raise ValueError("각 제목에는 적어도 한 개의 실제 단어가 필요합니다.")
        if np.any(ids < 0) or np.any(ids >= len(self.vectors)):
            raise ValueError("단어 ID가 어휘 범위를 벗어났습니다.")
        mask = np.arange(ids.shape[1])[None, :] < lengths[:, None]
        if np.any(ids[mask] == self.pad_id) or np.any(ids[~mask] != self.pad_id):
            raise ValueError("실제 단어 뒤에만 PAD를 배치해야 합니다.")
        return ids, lengths, mask

    def forward(self, ids, lengths):
        ids, lengths, mask = self._validate(ids, lengths)
        embeddings = self.vectors[ids]
        if self.train_unk:
            embeddings[ids == self.unk_id] = self.unk_vector
            self._embedding_cache = (ids, lengths, mask)
        self.last_attention = None
        if self.kind == "A":
            representation = np.sum(embeddings * mask[:, :, None], axis=1) / lengths[:, None]
            self._representation_cache = None
        else:
            # stateful=False: 다른 제목/미니배치의 상태가 이어지지 않는다.
            states = self.encoder.forward(embeddings)
            if self.kind == "B":
                representation = states[np.arange(len(ids)), lengths - 1]
                self._representation_cache = (states.shape, lengths)
            else:
                representation, weights, cache = attention_forward(states, lengths)
                self.last_attention = weights
                self._representation_cache = cache
        representation = representation.astype(np.float32, copy=False)
        pre_activation = representation @ self.W1 + self.b1
        hidden = np.maximum(pre_activation, 0)
        self._head_cache = (representation, pre_activation, hidden)
        self._loss_cache = None
        return hidden @ self.W2 + self.b2

    def loss(self, ids, lengths, labels):
        scores = self.forward(ids, lengths)
        labels = np.asarray(labels)
        if labels.shape != (len(scores),) or not np.issubdtype(labels.dtype, np.integer) or np.any((labels < 0) | (labels >= 7)):
            raise ValueError("각 제목의 정답 번호 0~6을 지정하세요.")
        shifted = scores - scores.max(axis=1, keepdims=True)
        log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        self._loss_cache = (np.exp(log_probs), labels)
        return float(-log_probs[np.arange(len(labels)), labels].mean())

    def backward(self):
        if self._loss_cache is None:
            raise RuntimeError("loss를 계산한 뒤 backward를 호출하세요.")
        probs, labels = self._loss_cache
        dscores = probs.copy()
        dscores[np.arange(len(labels)), labels] -= 1
        dscores /= len(labels)
        representation, pre_activation, hidden = self._head_cache
        self.head_grads[2][...] = hidden.T @ dscores
        self.head_grads[3][...] = dscores.sum(axis=0)
        dhidden = dscores @ self.W2.T
        dhidden *= pre_activation > 0
        self.head_grads[0][...] = representation.T @ dhidden
        self.head_grads[1][...] = dhidden.sum(axis=0)
        drepresentation = dhidden @ self.W1.T
        if self.kind == "B":
            shape, lengths = self._representation_cache
            dstates = np.zeros(shape, dtype=np.float32)
            dstates[np.arange(len(lengths)), lengths - 1] = drepresentation
            dembeddings = self.encoder.backward(dstates)
        elif self.kind == "C":
            dembeddings = self.encoder.backward(attention_backward(drepresentation, self._representation_cache))
        if self.train_unk:
            ids, lengths, mask = self._embedding_cache
            if self.kind == "A":
                dembeddings = (drepresentation[:, None, :] * mask[:, :, None]
                               / lengths[:, None, None])
            self.unk_grad[...] = dembeddings[ids == self.unk_id].sum(axis=0)
        # 공통 CBOW 행렬은 고정한다. 선택한 실험만 별도 UNK 벡터를 갱신한다.

    def predict_proba(self, ids, lengths):
        scores = self.forward(ids, lengths)
        scores -= scores.max(axis=1, keepdims=True)
        probs = np.exp(scores)
        return probs / probs.sum(axis=1, keepdims=True)


def evaluate_model(model, examples, batch_size, pad_id):
    from .data import batches, classification_metrics
    labels, predictions = [], []
    for _, (ids, lengths, target) in batches(examples, batch_size, pad_id):
        if target is None:
            raise ValueError("평가에는 정답 라벨이 필요합니다.")
        probabilities = model.predict_proba(ids, lengths)
        labels.extend(target.tolist())
        predictions.extend(probabilities.argmax(axis=1).tolist())
    return classification_metrics(labels, predictions)
