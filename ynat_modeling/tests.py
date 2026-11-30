"""합성 입력으로만 검사한다. 실제 학습/평가 자료와 성적 기록은 사용하지 않는다."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
from .data import Example, load_vocab, load_examples, check_disjoint, collate, classification_metrics
from .models import NewsClassifier, attention_forward, attention_backward
from .cbow import CBOW, NegativeSampler, make_contexts
from .artifacts import write_npz, load_vectors, save_checkpoint, load_checkpoint


class DataTests(unittest.TestCase):
    def test_given_vocab_ids_are_not_reordered(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "vocab.tsv"
            path.write_text("id\ttoken\n2\t고양이\n0\t<PAD>\n3\t개\n1\t<UNK>\n", encoding="utf-8")
            vocab = load_vocab(path, 0, 1)
            self.assertEqual(vocab.token_to_id["고양이"], 2)
            self.assertEqual(vocab.token_to_id["개"], 3)
            samples = Path(folder) / "examples.jsonl"
            samples.write_text('{"guid":"fixture","tokens":["개","새단어"],"label":0}\n', encoding="utf-8")
            self.assertEqual(load_examples(samples, vocab)[0].input_ids, (3, 1))

    def test_split_overlap_is_rejected(self):
        with self.assertRaises(ValueError):
            check_disjoint([Example("same", (2,), 0)], [Example("same", (3,), 1)])

    def test_title_boundaries(self):
        examples = [Example("a", (2, 3, 4), 0), Example("b", (5, 6, 7), 1)]
        contexts, targets = make_contexts(examples, 1)
        np.testing.assert_array_equal(contexts, [[2, 4], [5, 7]])
        np.testing.assert_array_equal(targets, [3, 6])

    def test_metrics_keep_all_seven_labels(self):
        metrics = classification_metrics([0, 1], [0, 1])
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertAlmostEqual(metrics["macro_f1"], 2 / 7)
        self.assertEqual(len(metrics["confusion_matrix"]), 7)


class NPZDataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)
        path = self.folder / "vocab.tsv"
        path.write_text("id\ttoken\ttrain_freq\n0\t[PAD]\t0\n1\t[UNK]\t0\n"
                        "2\tfirst\t3\n3\tsecond\t2\n4\tthird\t1\n", encoding="utf-8")
        self.vocab = load_vocab(path, 0, 1)

    def arrays(self):
        return {
            "input_ids": np.array([[2, 1, 0], [4, 3, 2]], dtype=np.int32),
            "attention_mask": np.array([[1, 1, 0], [1, 1, 1]], dtype=np.int8),
            "length": np.array([2, 3], dtype=np.int16),
            "label": np.array([6, 0], dtype=np.int8),
            "guid": np.array(["source-b", "source-a"]),
        }

    def read(self, arrays, require_labels=True):
        path = self.folder / "fixture.npz"
        np.savez_compressed(path, **arrays)
        return load_examples(path, self.vocab, require_labels=require_labels)

    def test_npz_preserves_rows_ids_labels_and_unknown(self):
        examples = self.read(self.arrays())
        self.assertEqual(examples, [Example("source-b", (2, 1), 6),
                                    Example("source-a", (4, 3, 2), 0)])
        ids, lengths, labels = collate(examples, self.vocab.pad_id)
        np.testing.assert_array_equal(ids, self.arrays()["input_ids"])
        np.testing.assert_array_equal(lengths, [2, 3])
        np.testing.assert_array_equal(labels, [6, 0])
        json_path = self.folder / "same.jsonl"
        json_path.write_text(
            '{"guid":"source-b","input_ids":[2,1,0],"length":2,"label":6}\n'
            '{"guid":"source-a","input_ids":[4,3,2],"label":0}\n', encoding="utf-8")
        self.assertEqual(examples, load_examples(json_path, self.vocab))

    def test_npz_rejects_mask_length_disagreement(self):
        for mask in ([[1, 0, 1], [1, 1, 1]], [[1, 2, 0], [1, 1, 1]],
                     [[1, 1, 1], [1, 1, 1]]):
            with self.subTest(mask=mask):
                arrays = self.arrays()
                arrays["attention_mask"] = np.array(mask, dtype=np.int8)
                with self.assertRaises(ValueError):
                    self.read(arrays)

    def test_npz_rejects_padding_and_label_errors(self):
        for name, value in (
            ("input_ids", np.array([[2, 1, 4], [4, 3, 2]], dtype=np.int32)),
            ("input_ids", np.array([[2, 0, 0], [4, 3, 2]], dtype=np.int32)),
            ("input_ids", np.array([[2, 5, 0], [4, 3, 2]], dtype=np.int32)),
            ("label", np.array([7, 0], dtype=np.int8)),
        ):
            with self.subTest(name=name, value=value.tolist()):
                arrays = self.arrays()
                arrays[name] = value
                with self.assertRaises(ValueError):
                    self.read(arrays)

    def test_npz_rejects_missing_arrays_shapes_and_noninteger_ids(self):
        variants = [
            ("input_ids", self.arrays()["input_ids"].astype(np.float64)),
            ("length", np.array([[2], [3]], dtype=np.int16)),
            ("length", np.array([0, 3], dtype=np.int16)),
            ("length", np.array([4, 3], dtype=np.int16)),
            ("label", np.array([[6], [0]], dtype=np.int8)),
            ("guid", np.array(["source-b"])),
            ("attention_mask", np.array([[1, 1], [1, 1]], dtype=np.int8)),
            ("input_ids", np.empty((0, 3), dtype=np.int32)),
        ]
        for name, value in variants:
            with self.subTest(name=name, shape=value.shape):
                arrays = self.arrays()
                arrays[name] = value
                with self.assertRaises(ValueError):
                    self.read(arrays)
        arrays = self.arrays()
        del arrays["attention_mask"]
        with self.assertRaises(ValueError):
            self.read(arrays)

    def test_npz_rejects_duplicate_guids_and_object_arrays(self):
        for guids in (np.array(["same", "same"]),
                      np.array(["source-b", "source-a"], dtype=object)):
            with self.subTest(dtype=str(guids.dtype)):
                arrays = self.arrays()
                arrays["guid"] = guids
                with self.assertRaises(ValueError):
                    self.read(arrays)

    def test_npz_missing_labels_allowed_only_for_prediction(self):
        arrays = self.arrays()
        del arrays["label"]
        with self.assertRaises(ValueError):
            self.read(arrays)
        examples = self.read(arrays, require_labels=False)
        self.assertTrue(all(example.label is None for example in examples))


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.vectors = np.random.default_rng(2).normal(0, 0.2, (8, 4)).astype("f")
        self.vectors[0] = 2.0
        self.examples = [Example("a", (2, 3), 1), Example("b", (4, 5, 6), 2)]

    def test_padding_does_not_change_predictions(self):
        short = collate(self.examples, 0)
        long = collate(self.examples, 0, width=7)
        for kind in ("A", "B", "C"):
            with self.subTest(model=kind):
                model = NewsClassifier(kind, self.vectors, 0)
                expected = model.predict_proba(short[0], short[1])
                actual = model.predict_proba(long[0], long[1])
                np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-6)

    def test_recurrent_state_does_not_leak_between_calls(self):
        for kind in ("B", "C"):
            model = NewsClassifier(kind, self.vectors, 0)
            ids, lengths, _ = collate(self.examples[:1], 0)
            expected = model.predict_proba(ids, lengths)
            other_ids, other_lengths, _ = collate(self.examples[1:], 0)
            model.predict_proba(other_ids, other_lengths)
            np.testing.assert_allclose(model.predict_proba(ids, lengths), expected, atol=1e-6)

    def test_gradients_and_frozen_vectors(self):
        ids, lengths, labels = collate(self.examples, 0)
        for kind in ("A", "B", "C"):
            with self.subTest(model=kind):
                model = NewsClassifier(kind, self.vectors, 0)
                initial_vectors = model.vectors.copy()
                initial_params = [p.copy() for p in model.params]
                before = model.loss(ids, lengths, labels)
                model.backward()
                self.assertTrue(all(np.isfinite(g).all() for g in model.grads))
                for parameter, grad in zip(model.params, model.grads):
                    parameter -= 0.001 * grad
                self.assertTrue(any(not np.array_equal(p, old) for p, old in zip(model.params, initial_params)))
                np.testing.assert_array_equal(model.vectors, initial_vectors)
                self.assertLess(model.loss(ids, lengths, labels), before)

    def test_checkpoint_roundtrip_and_binding(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            vocab_path = folder / "vocab.tsv"
            vocab_path.write_text("id\ttoken\n" + "".join(str(i) + "\tt" + str(i) + "\n" for i in range(8)), encoding="utf-8")
            vocab = load_vocab(vocab_path, 0, 1)
            vectors_path = folder / "vectors.npz"
            write_npz(vectors_path, {"vocab_sha256": vocab.sha256, "vocab_size": 8,
                                    "pad_id": 0, "unk_id": 1}, vectors=self.vectors)
            vectors, _, digest = load_vectors(vectors_path, vocab)
            ids, lengths, _ = collate(self.examples, 0)
            for kind in ("A", "B", "C"):
                model = NewsClassifier(kind, vectors, 0)
                path = folder / (kind + ".npz")
                save_checkpoint(path, model, {"vectors_sha256": digest, "settings": {"seed": 42}})
                loaded, _ = load_checkpoint(path, vectors, digest, 0)
                np.testing.assert_allclose(loaded.predict_proba(ids, lengths), model.predict_proba(ids, lengths), atol=1e-7)
                with self.assertRaises(ValueError):
                    load_checkpoint(path, vectors, "wrong-file", 0)

    def test_attention_mask_and_query_gradient(self):
        rng = np.random.default_rng(10)
        states = rng.normal(size=(2, 4, 3))
        lengths = np.array([2, 4])
        upstream = rng.normal(size=(2, 3))
        _, weights, cache = attention_forward(states, lengths)
        np.testing.assert_allclose(weights.sum(axis=1), 1)
        np.testing.assert_array_equal(weights[0, 2:], 0)
        analytic = attention_backward(upstream, cache)
        numeric = np.zeros_like(states)
        epsilon = 1e-5
        for index in np.ndindex(states.shape):
            original = states[index]
            states[index] = original + epsilon
            plus = float(np.sum(attention_forward(states, lengths)[0] * upstream))
            states[index] = original - epsilon
            minus = float(np.sum(attention_forward(states, lengths)[0] * upstream))
            states[index] = original
            numeric[index] = (plus - minus) / (2 * epsilon)
        np.testing.assert_allclose(analytic, numeric, atol=1e-6, rtol=1e-5)


class CBOWTests(unittest.TestCase):
    def sampler(self):
        return NegativeSampler(np.array([2, 2, 2, 3, 3, 4, 5, 6]), 8, 0, sample_size=2, seed=2)

    def test_sampling_respects_existing_sparse_ids(self):
        targets = np.array([2, 3, 5])
        sample = self.sampler().sample(targets)
        self.assertFalse(np.any(sample == targets[:, None]))
        self.assertTrue(np.all(np.isin(sample, [2, 3, 4, 5, 6])))
        self.assertTrue(all(len(set(row.tolist())) == 2 for row in sample))

    def test_repeated_id_gradient(self):
        model = CBOW(8, 3, 2, self.sampler(), dtype=np.float64)
        contexts = np.array([[2, 2], [4, 2]])
        targets = np.array([3, 5])
        negatives = np.array([[4, 6], [3, 6]])
        model.loss(contexts, targets, negatives)
        model.backward()
        analytic = [g.copy() for g in model.grads]
        for which, index in ((0, (2, 1)), (1, (6, 2)), (1, (3, 0))):
            parameter = model.params[which]
            original, epsilon = parameter[index], 1e-5
            parameter[index] = original + epsilon
            plus = model.loss(contexts, targets, negatives)
            parameter[index] = original - epsilon
            minus = model.loss(contexts, targets, negatives)
            parameter[index] = original
            self.assertAlmostEqual(analytic[which][index], (plus - minus) / (2 * epsilon), places=6)
        np.testing.assert_array_equal(analytic[0][0], 0)


class RobustnessTests(unittest.TestCase):
    def test_word_dropout_preserves_original_and_padding(self):
        from .augmentation import replace_with_unk
        ids = np.array([[2, 3, 0, 0], [4, 1, 5, 0]], dtype=np.int64)
        original = ids.copy()
        lengths = np.array([2, 3])
        all_unknown = replace_with_unk(ids, lengths, 1, 1.0, np.random.default_rng(3))
        np.testing.assert_array_equal(all_unknown, [[1, 1, 0, 0], [1, 1, 1, 0]])
        np.testing.assert_array_equal(ids, original)
        np.testing.assert_array_equal(replace_with_unk(ids, lengths, 1, 0.0, np.random.default_rng(3)), ids)
        first = replace_with_unk(ids, lengths, 1, 0.5, np.random.default_rng(8))
        second = replace_with_unk(ids, lengths, 1, 0.5, np.random.default_rng(8))
        np.testing.assert_array_equal(first, second)
        self.assertFalse(np.shares_memory(first, ids))

    def test_invalid_dropout_inputs_are_rejected(self):
        from .augmentation import replace_with_unk
        for probability in (-0.1, 1.1, np.nan):
            with self.assertRaises(ValueError):
                replace_with_unk(np.array([[2, 0]]), np.array([1]), 1, probability, np.random.default_rng(1))
        with self.assertRaises(ValueError):
            replace_with_unk(np.array([[2, 0]]), np.array([3]), 1, 0.1, np.random.default_rng(1))

    def test_learned_unk_gradients_and_frozen_base_vectors(self):
        vectors = np.random.default_rng(7).normal(0, 0.2, (8, 4)).astype('f')
        examples = [Example('a', (1, 2, 1), 1), Example('b', (3, 1), 2)]
        ids, lengths, labels = collate(examples, 0)
        for kind in ('A', 'B', 'C'):
            with self.subTest(model=kind):
                model = NewsClassifier(kind, vectors, 0, unk_id=1, train_unk=True)
                original_vectors = vectors.copy()
                model.loss(ids, lengths, labels)
                model.backward()
                analytic = model.unk_grad.copy()
                numeric = np.zeros(4, dtype='f')
                for j in range(4):
                    original = float(model.unk_vector[j]);epsilon = 1e-3
                    model.unk_vector[j] = original + epsilon
                    plus = model.loss(ids, lengths, labels)
                    model.unk_vector[j] = original - epsilon
                    minus = model.loss(ids, lengths, labels)
                    model.unk_vector[j] = original
                    numeric[j] = (plus - minus) / (2 * epsilon)
                np.testing.assert_allclose(analytic, numeric, atol=1.5e-4, rtol=0.03)
                self.assertGreater(float(np.linalg.norm(analytic)), 0)
                model.unk_vector -= 0.1 * analytic
                np.testing.assert_array_equal(vectors, original_vectors)
                np.testing.assert_array_equal(model.vectors, original_vectors)
                self.assertFalse(np.array_equal(model.unk_vector, vectors[1]))

    def test_learned_unk_roundtrip_and_padding(self):
        vectors = np.random.default_rng(11).normal(0, 0.2, (8, 4)).astype('f')
        examples = [Example('a', (1, 1), 1), Example('b', (2, 1, 3), 2)]
        ids, lengths, labels = collate(examples, 0)
        long_ids, _, _ = collate(examples, 0, width=8)
        with tempfile.TemporaryDirectory() as folder:
            for kind in ('A', 'B', 'C'):
                model = NewsClassifier(kind, vectors, 0, unk_id=1, train_unk=True)
                model.unk_vector += 0.2
                expected = model.predict_proba(ids, lengths)
                np.testing.assert_allclose(model.predict_proba(long_ids, lengths), expected, atol=1e-6)
                path = Path(folder) / (kind + '.npz')
                save_checkpoint(path, model, {'vectors_sha256':'fixture','settings':{'seed':42}})
                loaded, metadata = load_checkpoint(path, vectors, 'fixture', 0)
                self.assertTrue(metadata['train_unk'])
                np.testing.assert_array_equal(loaded.unk_vector, model.unk_vector)
                np.testing.assert_allclose(loaded.predict_proba(ids, lengths), expected, atol=1e-7)

    def test_legacy_checkpoint_still_loads(self):
        vectors = np.random.default_rng(12).normal(0, 0.2, (8, 4)).astype('f')
        model = NewsClassifier('B', vectors, 0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'legacy.npz'
            write_npz(path, {'kind':'B','dim':4,'param_count':len(model.params),
                            'vectors_sha256':'legacy','settings':{'seed':42}},
                      **{'p_' + str(i):p for i,p in enumerate(model.params)})
            loaded, _ = load_checkpoint(path, vectors, 'legacy', 0)
            self.assertFalse(loaded.train_unk)
            ids = np.array([[1, 2]])
            lengths = np.array([2])
            np.testing.assert_array_equal(loaded.predict_proba(ids, lengths),model.predict_proba(ids, lengths))

    def test_invalid_learned_unk_id_is_rejected(self):
        vectors = np.ones((8,4), dtype='f')
        for unk_id in (None, -1, 0, 8):
            with self.assertRaises(ValueError):
                NewsClassifier('B', vectors, 0, unk_id=unk_id, train_unk=True)


if __name__ == "__main__":
    unittest.main()
