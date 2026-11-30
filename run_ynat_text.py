"""공식 YNAT 원문으로 학습한 새 분류기의 추론만 실행합니다. TITLES를 수정해 사용하세요."""
from pathlib import Path
from ynat_modeling.data import LABELS
from ynat_modeling.text_features import SavedTextClassifier

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / 'output/ynat_social_improvement_20261109/final_model'
# 공식 내부 검증 자료에서 가져온 실행 확인용 제목입니다.
TITLES = ['설 앞두고 현금 방출', 'K리그 외국인 사령탑 모시기…전남도 감독 후보 5명 압축', 'CJ ENM에 스튜디오드래곤 지분매각 추진 조회공시 요구']


def main():
    if not TITLES or any(not isinstance(t, str) or not t.strip() for t in TITLES):
        raise ValueError('TITLES에 비어 있지 않은 뉴스 제목을 넣으세요.')
    model = SavedTextClassifier(MODEL_DIR)
    for title, prediction in zip(TITLES, model.predict(TITLES), strict=True):
        print(f'{LABELS[int(prediction)]}: {title}')


if __name__ == '__main__':
    main()
