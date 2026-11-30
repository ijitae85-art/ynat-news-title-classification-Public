"""Focused tests for leakage boundaries, typography invariance and portable inference."""
from pathlib import Path
import json
import tempfile
import unittest
import numpy as np
from sklearn.svm import LinearSVC
from .text_features import TextFeatures, SavedTextClassifier, save_text_model, typography_view, canonical_title


class TextFeatureTests(unittest.TestCase):
    def test_typography_preserves_lexical_sequence(self):
        for title in ['수능·대입…교육청 7월 2일 설명회', '최저임금 10,000원…노사 협의', '방역 “강화” 안 한다', 'ＩＴ 기술 발표']:
            self.assertEqual(canonical_title(title), canonical_title(typography_view(title)))
        self.assertNotEqual('수능·대입', typography_view('수능·대입'))

    def test_feature_vocabulary_excludes_unseen_validation(self):
        feature = TextFeatures('word')
        feature.fit_transform(['학교 학생 교육', '학교 학생 수업', '경제 시장 주가', '경제 시장 금융'])
        before = dict(feature.parts[0][1].vocabulary_)
        feature.transform(['새검증전용단어 학교'])
        self.assertEqual(before, feature.parts[0][1].vocabulary_)
        self.assertNotIn('새검증전용단어', before)

    def test_official_join_rejects_wrong_label_or_guid(self):
        from .train_text_experiment import audit_join
        raw = {'train_1': {'guid': 'train_1', 'title': '학교 수업 안내', 'label': '사회'}}
        self.assertEqual(audit_join(raw, ['train_1'], [2], {'사회': 2})[0]['title'], '학교 수업 안내')
        with self.assertRaisesRegex(ValueError, 'label mismatch'):
            audit_join(raw, ['train_1'], [1], {'사회': 2})
        with self.assertRaisesRegex(ValueError, 'Missing official'):
            audit_join(raw, ['unknown'], [2], {'사회': 2})
        with self.assertRaisesRegex(ValueError, 'Duplicate GUID'):
            audit_join(raw, ['train_1', 'train_1'], [2, 2], {'사회': 2})

    def test_prepared_rows_never_overwrite_conflicting_content(self):
        from .train_text_experiment import write_jsonl, read_jsonl
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'rows.jsonl'
            original=[{'guid':'train_1','title':'학교 수업','label':2}]
            write_jsonl(path,original)
            write_jsonl(path,original)
            with self.assertRaises(FileExistsError):
                write_jsonl(path,[{'guid':'train_1','title':'다른 내용','label':2}])
            self.assertEqual(read_jsonl(path),original)

    def test_roundtrip_all_feature_kinds(self):
        groups = ['과학 기술 연구', '경제 금융 시장', '사회 교육 노동', '문화 공연 영화', '세계 외교 해외', '스포츠 야구 축구', '정치 국회 정당']
        titles = [f'{group} 발표 {repeat}' for group in groups for repeat in range(3)]
        y = np.repeat(np.arange(7), 3)
        with tempfile.TemporaryDirectory() as temp:
            for kind in ['word', 'char', 'hybrid']:
                feature = TextFeatures(kind); x = feature.fit_transform(titles)
                model = LinearSVC(dual='auto', random_state=42).fit(x, y)
                folder = Path(temp)/kind
                save_text_model(folder, feature, model, {'test': True})
                loaded = SavedTextClassifier(folder)
                self.assertTrue(np.allclose(model.decision_function(x), loaded.decision_function(titles), rtol=1e-6, atol=1e-6))
                self.assertTrue(np.array_equal(model.predict(x), loaded.predict(titles)))
                with (folder/'weights.npz').open('ab') as f:f.write(b'corruption')
                with self.assertRaisesRegex(ValueError, 'SHA256'):
                    SavedTextClassifier(folder)


if __name__ == '__main__':
    unittest.main()
