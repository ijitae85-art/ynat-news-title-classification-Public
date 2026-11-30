# 한국어 뉴스 제목 분야 분류 (KLUE-TC YNAT)

강남대학교 기계학습 미니프로젝트 #2

- 팀원: 이진성, 황지태, 김환희
- 발표: 황지태

뉴스 제목만 보고 7개 분야(IT과학, 경제, 사회, 생활문화, 세계, 스포츠, 정치) 중 하나로 분류합니다.
먼저 같은 CBOW 단어 벡터를 쓰는 신경망 세 개(A 평균, B LSTM, C LSTM+Attention)를 비교했습니다.
그다음 가장 많이 틀린 사회 분야를 분석하고, 별도 TF-IDF + LinearSVC 분류기로 추가 개선 실험을 했습니다.

## 결과 요약

### 기본 모델 비교 (CBOW 100차원 고정, seed 42)

| 모델 | 문장 표현 방식 | 내부 검증 Macro-F1 | 공식 Dev 정확도 | 공식 Dev Macro-F1 |
| --- | --- | ---: | ---: | ---: |
| A | PAD를 뺀 단어 벡터 평균 | 0.6552 | 51.55% | 0.5422 |
| **B** | **LSTM 마지막 유효 은닉 상태** | **0.7097** | **57.47%** | **0.5944** |
| C | LSTM + Attention 가중합 | 0.6965 | 56.34% | 0.5851 |

내부 검증 Macro-F1로 B를 고른 뒤 공식 Dev를 평가했습니다.

### 추가 실험: TF-IDF(문자 2~5그램 + 단어 1~2그램) + LinearSVC

| 지표 | 기본 B | TF-IDF + LinearSVC |
| --- | ---: | ---: |
| 공식 Dev 정확도 | 57.47% | 79.71% |
| 공식 Dev Macro-F1 | 0.5944 | 0.7964 |
| 사회 분야 Recall | 42.34% | 75.36% |
| 사회 → 생활문화 오분류 | 916건 | 218건 |

추가 모델의 설정은 내부 검증 Macro-F1(0.8354)로 골랐고, Dev 점수는 선택에 쓰지 않았습니다.
다만 공식 Dev는 앞선 오류 분석에서 이미 살펴본 자료라서, 완전히 새로운 시험 결과는 아닙니다.

## 빠른 시연

```bash
pip install -r requirements.txt
python -B demo_predict.py
```

출력 (2026-11-30 실행 확인):

```text
사회: 왜 수소충전소만 더 멀리 떨어져야 하나 한경연 규제개혁 건의
경제: 실업급여 신청은 늘고 채용은 중단…현실화하는 고용 위기
사회: 서울 지하철 파업 예고에 출근길 불편 우려
```

- 첫 번째와 두 번째는 공식 Dev의 원문 제목이고, 정답은 둘 다 사회입니다.
- 두 번째는 기본 B는 맞혔지만 새 모델은 틀린 사례입니다.
- 세 번째는 직접 만든 예시 제목입니다.
- 세 제목을 분류한 뒤 `새 제목 입력` 창이 나오며, 제목을 입력하면 바로 분류합니다. 엔터만 누르면 끝납니다.
- 제목은 줄이지 말고 전체를 넣어야 합니다. 예를 들어 첫 번째 제목을 앞부분까지만 넣으면 IT과학으로 나옵니다.

## 폴더 구조

```text
README.md                    이 문서
requirements.txt             시연·추론용 (numpy 2.3.5, scipy 1.16.3, scikit-learn 1.7.2)
environment.yml              전체 학습 환경 (Python 3.13.9, matplotlib 포함)
demo_predict.py              발표 시연용 실행 파일
run_ynat.py                  A/B/C 학습·평가 워크플로 (MODE: smoke / train / evaluate)
run_ynat_text.py             TF-IDF + LinearSVC 최종 모델 추론
ynat_modeling/               구현 코드 (자세한 설명은 ynat_modeling/README.md)
  cbow.py, train_cbow.py       제목으로 CBOW 단어 벡터 학습 (네거티브 샘플링)
  models.py                    A/B/C 분류기, PAD 처리, Attention 순전파·역전파
  train_models.py              A/B/C 학습과 내부 검증 기준 선택
  text_features.py             TF-IDF + LinearSVC 저장 모델
  train_text_experiment.py     추가 실험 학습
deep-learning-from-scratch-2-master/common/   교재 공통 코드 (TimeLSTM, Adam)
YNAT_전처리_확인자료/outputs/                 전처리 결과 (어휘 사전, 분할 목록, 입력 배열)
output/
  ynat_train_20261108_000742_348028/          A/B/C 학습 결과, 저장 모델, CBOW 벡터, 보고서
  ynat_robustness_20261108_011023/            후속 실험 4개 (단어 가림, UNK 처리)
  ynat_learningrate_20261108_011943/          후속 실험 2개 (학습률)
  ynat_prediction_review_20261108/            예측 검토와 사회 분야 오류 분석
  ynat_social_improvement_20261109/           TF-IDF + LinearSVC 실험, 최종 모델, KLUE 원본
presentation/                발표 자료 (슬라이드별 노트에 발표 대본)
```

각 결과 폴더의 `report.html`을 브라우저로 열면 그래프와 표를 볼 수 있습니다.

## 구현 내용

- **CBOW 단어 벡터**: 학습 분할 제목만으로 100차원 벡터를 학습했습니다.
  - 윈도 2, 네거티브 샘플링 5개(0.75제곱 분포), 5에포크입니다.
  - 학습한 벡터는 A/B/C에서 똑같이 고정해 썼습니다.
- **A/B/C 분류기**:
  - LSTM은 교재의 TimeLSTM을 그대로 썼습니다.
  - PAD를 계산에서 빼는 처리는 직접 구현했습니다. A는 평균, B는 마지막 유효 상태 선택, C는 Softmax 마스크로 뺍니다.
  - Attention의 순전파·역전파도 직접 구현했습니다.
  - 분류기는 세 모델이 같습니다(은닉층 100, ReLU, 출력 7개).
  - 손실은 Softmax와 교차 엔트로피 오차입니다.
  - Adam(학습률 0.001)으로 최대 20에포크 학습하고, 내부 검증 Macro-F1 기준 patience 3으로 조기 종료했습니다.
- **추가 실험**:
  - 학습 데이터에서 중복 47건, 검증 제목과 겹치는 7건, 라벨 충돌 4건을 뺐습니다.
  - 사회 제목의 문장부호·띄어쓰기 변형 695건을 더했습니다(새 기사 아님).
  - 사회 분야 가중치는 1.5, LinearSVC C는 0.5입니다.

## 재현 방법

```bash
conda env create -f environment.yml    # 또는 같은 버전으로 pip 설치
python -B run_ynat.py                  # MODE="smoke": 소량 동작 확인
```

- 전체 학습은 `run_ynat.py`의 `MODE`를 `"train"`으로 바꿔 실행합니다.
- 최종 평가는 `MODE`를 `"evaluate"`로 바꾸고 `EVALUATION_RUN`에 학습 폴더를 지정합니다.
- CBOW 학습에는 CPU에서 약 25분이 걸렸습니다.
- 저장된 모델(`output/.../models/`, `final_model/`)이 있으므로, 다시 학습하지 않아도 결과를 확인할 수 있습니다.

## 데이터 출처와 라이선스

- 데이터: KLUE-TC (YNAT) v1.1, KLUE-benchmark/KLUE
  - https://github.com/KLUE-benchmark/KLUE
  - commit `3efd98708a40ff49251fddde35453f8fbb11f536`
- 인용: Park et al. (2021), KLUE: Korean Language Understanding Evaluation
- 라이선스: CC-BY-SA 4.0
  - 원본 파일과 라이선스: `output/ynat_social_improvement_20261109/sources/`
  - 파일 해시: `source_manifest.json`
- 이 저장소의 전처리·파생 데이터도 같은 라이선스 조건을 따릅니다.
- 교재 코드: 『밑바닥부터 시작하는 딥러닝 2』 공개 코드
  - 라이선스: `deep-learning-from-scratch-2-master/LICENSE.md`

## 용량 때문에 제외한 자료

- 원래 작업 묶음(약 460MB)에서 **같은 내용의 사본만** 뺐습니다.
- 뺀 사본은 다음과 같습니다.
  - 실행할 때마다 저장한 코드 사본(`source_snapshot/`)
  - 결과 폴더를 다시 압축한 zip 파일
  - 후속 실험마다 복사된 CBOW 벡터
  - 최종 선택 전 후보 모델들(`candidates/`)
- 최종 결과, 저장 모델, 원본 데이터, 구현 코드는 모두 포함했습니다.
- `ynat_modeling/README.md`에 나오는 zip 링크는 위 이유로 빠져 있습니다. 같은 내용이 압축을 푼 폴더로 들어 있습니다.

## 한계

- 단일 seed(42) 결과이며, 여러 seed의 평균은 확인하지 않았습니다.
- 공식 Dev를 오류 분석에도 썼으므로 완전히 독립된 평가는 아닙니다.
- 추가 실험은 데이터 정제, 가중치, 표현 방식, 분류기를 함께 바꿨습니다. 그래서 향상을 한 가지 요인의 효과로 볼 수 없습니다.
- 공백 토큰화 때문에 Dev 토큰의 37.32%가 UNK입니다.
