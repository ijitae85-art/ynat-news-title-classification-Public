"""발표 시연용: 최종 TF-IDF + LinearSVC 모델로 제목 3개를 분류한 뒤,
새 제목을 직접 입력받아 분류합니다. 엔터만 누르면 끝납니다."""
from pathlib import Path
from ynat_modeling.data import LABELS
from ynat_modeling.text_features import SavedTextClassifier

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / 'output/ynat_social_improvement_20261109/final_model'
# 발표 시연용 제목: ①② 공식 Dev 원문 전체 제목, ③ 직접 만든 예시 제목
TITLES = ['왜 수소충전소만 더 멀리 떨어져야 하나 한경연 규제개혁 건의', '실업급여 신청은 늘고 채용은 중단…현실화하는 고용 위기', '서울 지하철 파업 예고에 출근길 불편 우려']


def main():
    if not TITLES or any(not isinstance(t, str) or not t.strip() for t in TITLES):
        raise ValueError('TITLES에 비어 있지 않은 뉴스 제목을 넣으세요.')
    model = SavedTextClassifier(MODEL_DIR)
    for title, prediction in zip(TITLES, model.predict(TITLES), strict=True):
        print(f'{LABELS[int(prediction)]}: {title}')

    print()
    while True:
        try:
            title = input('새 제목 입력 (엔터만 누르면 종료): ').strip()
        except EOFError:
            break
        if not title:
            break
        print(f'→ {LABELS[int(model.predict([title])[0])]}')


if __name__ == '__main__':
    main()
