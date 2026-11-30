"""Train-only text features and a portable, pickle-free linear news classifier."""
from pathlib import Path
import argparse
import json
import unicodedata
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from .data import LABELS, sha256_file


def canonical_title(text):
    return ''.join(c for c in unicodedata.normalize('NFKC', text).casefold() if c.isalnum())


def typography_view(text):
    """Keep every letter/digit in order; change punctuation to whitespace only."""
    normalized = unicodedata.normalize('NFKC', text)
    result = ' '.join(''.join(' ' if unicodedata.category(c).startswith('P') else c
                            for c in normalized).split())
    if canonical_title(result) != canonical_title(text):
        raise ValueError('Typography augmentation changed the lexical sequence.')
    return result


class TextFeatures:
    def __init__(self, kind):
        if kind not in ('word', 'char', 'hybrid'):
            raise ValueError('Expected word, char or hybrid features.')
        self.kind = kind
        self.parts = []
        common = dict(lowercase=True, min_df=2, sublinear_tf=True, dtype=np.float32, norm='l2')
        if kind in ('word', 'hybrid'):
            self.parts.append(('word', TfidfVectorizer(analyzer='word', ngram_range=(1, 2),
                token_pattern=r'(?u)\b\w+\b', max_features=150000, **common)))
        if kind in ('char', 'hybrid'):
            self.parts.append(('char', TfidfVectorizer(analyzer='char', ngram_range=(2, 5),
                max_features=200000, **common)))

    def fit_transform(self, train_titles):
        return normalize(sparse.hstack([v.fit_transform(train_titles) for _, v in self.parts], format='csr'))

    def transform(self, titles):
        return normalize(sparse.hstack([v.transform(titles) for _, v in self.parts], format='csr'))


def save_text_model(directory, features, classifier, metadata):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    arrays = {'coef': classifier.coef_, 'intercept': classifier.intercept_, 'classes': classifier.classes_}
    config = {'format_version': 1, 'kind': features.kind, 'labels': list(LABELS), 'parts': [], 'metadata': metadata}
    for name, vectorizer in features.parts:
        config['parts'].append({'name': name, 'vocabulary': vectorizer.vocabulary_})
        arrays[name + '_idf'] = vectorizer.idf_
    with (directory / 'weights.npz').open('xb') as f:
        np.savez_compressed(f, **arrays)
    config['weights_sha256'] = sha256_file(directory / 'weights.npz')
    with (directory / 'model.json').open('x', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, separators=(',', ':'), default=int)


class SavedTextClassifier:
    def __init__(self, directory):
        directory = Path(directory)
        config = json.loads((directory / 'model.json').read_text(encoding='utf-8'))
        if config['format_version'] != 1 or config['labels'] != list(LABELS):
            raise ValueError('Unsupported model format or label order.')
        if sha256_file(directory / 'weights.npz') != config['weights_sha256']:
            raise ValueError('Saved weight SHA256 mismatch.')
        self.features = TextFeatures(config['kind'])
        with np.load(directory / 'weights.npz', allow_pickle=False) as z:
            self.coef = z['coef'].copy(); self.intercept = z['intercept'].copy(); self.classes = z['classes'].copy()
            for (name, vectorizer), part in zip(self.features.parts, config['parts'], strict=True):
                if part['name'] != name:
                    raise ValueError('Feature order mismatch.')
                vectorizer.set_params(vocabulary=part['vocabulary'])
                vectorizer.idf_ = z[name + '_idf'].copy()
        count = sum(len(part['vocabulary']) for part in config['parts'])
        if self.coef.shape != (7, count) or self.intercept.shape != (7,) or not np.array_equal(self.classes, np.arange(7)):
            raise ValueError('Invalid classifier shape or classes.')
        if not np.isfinite(self.coef).all() or not np.isfinite(self.intercept).all():
            raise ValueError('Non-finite weights.')
        self.metadata = config['metadata']

    def decision_function(self, titles):
        return self.features.transform(titles) @ self.coef.T + self.intercept

    def predict(self, titles):
        return self.classes[self.decision_function(titles).argmax(axis=1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', required=True, type=Path)
    parser.add_argument('--text', required=True, nargs='+')
    args = parser.parse_args()
    model = SavedTextClassifier(args.model_dir)
    for text, scores in zip(args.text, model.decision_function(args.text), strict=True):
        prediction = int(model.classes[scores.argmax()])
        print(json.dumps({'title': text, 'predicted_id': prediction, 'predicted_label': LABELS[prediction],
                          'decision_scores_not_probabilities': dict(zip(LABELS, map(float, scores)))}, ensure_ascii=False))


if __name__ == '__main__':
    main()
