# 한국어 뉴스 제목 분류 — 모델링 구현과 실행

이진성 담당 모델링을 위한 NumPy CPU 패키지입니다. 기존 교재의 TimeLSTM과 Adam을 사용합니다.

**2026-11-09 추가 결과:** 공식 원문을 연결한 별도 문자·단어 분류기가 기존 공식 Dev에서 사회 재현율75.36%, 전체 정확도79.71%를 기록했습니다. 기존 CBOW/LSTM 결과와 모델은 보존합니다. 최신 [상세 보고서](../output/ynat_social_improvement_20261109/report.html), [추론 진입점](../run_ynat_text.py), [추론 묶음](../output/ynat_text_model_20261109.zip)을 확인하세요. 이미 분석했던 Dev의 후속 비교입니다.

## 확인된 상태

2026-11-08 KST 새 Cloud 환경에서 실제 실행을 완료했습니다.

- 소량 실행(`ynat_smoke_20261108_000658_699603`): 원본 train128/val64를 별도 복사해 CBOW/A/B/C 각1에포크를 실행했고, 저장된 A/B/C를 각각32건에서 다시 읽어 확률을 확인했습니다. SMOKE_OK, 종료 코드0.
- 전체 실행(`ynat_train_20261108_000742_348028`): CBOW100차원/5에포크, 분류 최대20에포크·patience3·seed42를 사용했습니다. TRAINING_OK와 체크포인트 재로딩 검사 통과, 하위 명령 종료 코드0.
- 어휘89,434, PAD0/UNK1, train41,110/val4,568/dev9,107, GUID 분할 중복0. 원본 입력7개를 변경하거나 재분할하지 않았습니다.
- Dev를 평가하기 전에 내부 검증 Macro-F1로 **B 모델**을 선택하고 `selection_before_dev.json`에 후보 체크포인트 해시와 선택 시각을 고정했습니다. 그 후 A/B/C의 보류 공식 Dev 평가를 실행했으며 EVALUATION_OK, 종료 코드0입니다. Dev 결과로 재학습하거나 선택을 바꾸지 않았습니다.

| 모델 | 선택 에포크 | 내부 val Macro-F1 | 공식 Dev 정확도 | 공식 Dev Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| A | 6 | 0.6552 | 51.55% | 0.5422 |
| B | 15 | 0.7097 | 57.47% | 0.5944 |
| C | 7 | 0.6965 | 56.34% | 0.5851 |

실제 결과는 [보고서](../output/ynat_train_20261108_000742_348028/report.html), [평가 JSON](../output/ynat_train_20261108_000742_348028/final_metrics.json), [결과 묶음](../output/ynat_train_20261108_000742_348028.zip)에서 확인합니다. 각 폴더에는 학습 이력·입력 검증·실행 명령/종료 코드·CBOW 벡터·모델·코드 사본을 보존합니다.

단일 seed의 기본 설정 실험입니다. train UNK=0이어서 UNK 벡터는 학습되지 않았고 val 토큰의23.24%, Dev 토큰의37.32%가 UNK입니다. 이 조건을 결과 해석에 포함해야 합니다. 이전 Windows 실행 로그는 별도 사용자 제공 기록이며 이번 Cloud 결과와 구분합니다.

원본 입력 ZIP은 `recovery/ynat-inputs-20261107`의 `3e8ea80fa3e5e57ede05e0678de53920058189a7`에 보존돼 있습니다. 이번 학습 산출물·문서·복원 입력은 로컬 미커밋 상태이며 GitHub에 추가 업로드하지 않았습니다.

## 파일

| 파일 | 역할 |
| --- | --- |
| data.py | 원본 사전 ID, NPZ/JSON/JSONL 입력, 길이·패딩·GUID 검사, 분류 지표 |
| verify_inputs.py | 제공된 묶음의 전체 행·마스크·라벨·분할 GUID를 읽기 전용으로 검사 |
| cbow.py / train_cbow.py | 제목 안에서 CBOW를 학습하고 공통 벡터 저장 |
| models.py / _textbook.py | A 평균, B LSTM, C LSTM+Attention, 교재 계층 연결 |
| train_models.py | 공통 벡터를 고정하고 내부 검증 Macro-F1로 A/B/C 선택 |
| evaluate.py / predict.py | 별도 최종 평가 / 이미 전처리한 새 제목 추론 |
| artifacts.py | 사전·입력·벡터 해시 연결, NPZ/JSON 저장 |
| tests.py / test_text_features.py | 기존23개 + 원문 분류기5개 검사 |

## 원본 입력

원본을 다시 토큰화하거나 재분할하지 않습니다. vocab.tsv를 재정렬하지 않고 명시된 ID를 그대로 사용합니다.
NPZ의 guid와 행 순서도 그대로 유지합니다. 실제 단어 구간만 Example로 읽고, 미니배치마다 오른쪽에 PAD를 붙입니다.

```text
YNAT_전처리_확인자료/outputs/
  vocab.tsv
  label2id.json
  split_train_guids.txt
  split_val_guids.txt
  ynat_inputs_train.npz
  ynat_inputs_val.npz
  ynat_inputs_dev.npz
```

NPZ에는 input_ids, attention_mask, length, guid와 학습용 label이 필요합니다.
마스크는 실제 위치 1/PAD 위치 0이고 length와 일치해야 합니다. 실제 구간에 PAD가 있거나 뒤쪽에 실제 ID가 있으면 거절합니다.
UNK(1)는 실제 토큰으로 포함합니다. dtype=object 및 pickle은 허용하지 않습니다.
verify_inputs는 제공된 89,434개 사전, 세 분할의 행 수와 폭16, 라벨 순서, GUID 목록의 분할 소속과 분할 간 중복을 확인합니다.
공식 Dev를 읽는 이 검사는 입력 무결성 검사이며 모델 예측·성능 평가·설정 선택은 하지 않습니다.

분류 번호는 IT과학=0, 경제=1, 사회=2, 생활문화=3, 세계=4, 스포츠=5, 정치=6입니다.
기존 JSON 배열/JSONL도 계속 지원합니다. guid/input_ids/label, 필요하면 length를 사용합니다. 추론에서는 label을 생략할 수 있습니다.

## VS Code에서 .py 파일로 진행하기

프로젝트 루트의 `run_ynat.py`를 열고 Microsoft Python 확장의 **Python 파일 실행**을 누릅니다.
현재 PC에서 확인된 인터프리터는 `C:\anaconda3\python.exe`입니다. 터미널은 실행 과정과 결과를 보여주는 창으로 사용합니다.
이 파일은 자신의 위치를 기준으로 데이터와 교재 코드를 찾고 같은 Python으로 기존 학습 모듈을 실행하므로, 별도의 긴 명령을 붙여넣을 필요가 없습니다.

```text
codex-backup-machine-learning-main/
  run_ynat.py
  ynat_modeling/
  deep-learning-from-scratch-2-master/
  YNAT_전처리_확인자료/outputs/
```

파일 위쪽의 `MODE`를 단계별로 사용합니다.

- `MODE = "smoke"` (기본값): 학습128건/내부검증64건의 원본 행을 별도 복사하고, CBOW와 A/B/C를 각각1에포크 학습합니다. 저장된 A/B/C를 다시 읽어 실제 입력32건에서 확률을 확인합니다. 완료 표시는 SMOKE_OK입니다. 이 결과는 동작 확인용입니다.
- 소량 학습 성공 후 `MODE = "train"`: 전체 train/val로 공통 CBOW와 A/B/C를 학습하고 저장 모델을 다시 읽습니다. 완료 표시는 TRAINING_OK입니다. 공식 Dev로 모델 성능을 평가하지 않습니다.
- 내부 검증으로 설정을 확정한 뒤 `MODE = "evaluate"`: `EVALUATION_RUN`에 성공한 전체 학습 폴더를 지정합니다. 예시는 `"output/ynat_train_날짜_시각"`처럼 출력된 폴더명 그대로 사용합니다. 입력 파일 해시가 당시 기록과 같은지 확인하고 공식 Dev를 별도 평가합니다. 완료 표시는 EVALUATION_OK입니다.

새 학습 실행은 매번 독립된 `output/ynat_smoke_...` 또는 `output/ynat_train_...` 폴더를 만듭니다. 이전 결과나 원본 입력을 덮어쓰지 않습니다.
결과 폴더에는 입력 검증 기록, 실행 설정, 실제 하위 명령의 종료 코드, CBOW 벡터·학습 기록, A/B/C 체크포인트·학습 기록과 내부 검증 비교가 저장됩니다.
모델 학습 중 오류가 발생하면 중단하고 workflow_result.json에 실패 상태를 기록합니다. 강제 종료는 성공 기록을 만들지 않습니다.
최종 평가에서는 선택한 전체 학습 폴더에 final_metrics.json을 저장합니다. 이미 같은 이름의 결과가 있으면 중단합니다.

입력 검사에 공식 Dev를 읽는 것과 공식 Dev의 모델 성능을 평가하는 것은 구분합니다. smoke/train의 입력 검사는 무결성 확인이며, Dev 성능 평가는 evaluate에서만 수행합니다.
아래 터미널 명령은 각 모듈을 개별 실행할 때 사용하는 대안입니다.

## Windows에서 먼저 실행할 검사

저장소 루트를 VS Code에서 엽니다. ynat_modeling과 deep-learning-from-scratch-2-master가 나란히 있어야 합니다.
사용자 PC에서 확인된 Python 전체 경로를 사용합니다. 다른 PC에서는 그 PC의 실제 경로로 바꾸세요.

```powershell
$ynatPython = "C:\anaconda3\python.exe"
$ynatInputs = Join-Path (Get-Location) "YNAT_전처리_확인자료\outputs"
& $ynatPython -m unittest ynat_modeling.tests -v
```

현재23개 검사 모두 OK이면 다음 입력 검사를 실행합니다.

```powershell
& $ynatPython -m ynat_modeling.verify_inputs --input-dir $ynatInputs
```

완료된 JSON의 status=OK, 분할 수와 cross_split_guid_overlap=0을 확인합니다. 출력에는 실제 파일의 SHA256과 토큰 단위 UNK 비율도 있습니다.
오류가 있으면 입력을 임의로 고치거나 필터링하지 말고 원인을 먼저 확인합니다.

## 학습 순서와 명령

입력 검사 후 소량 학습으로 저장·불러오기까지 확인한 다음 전체 학습을 진행합니다. 아래 명령은 각 모듈을 개별 실행하는 전체 학습 명령입니다. 위 Cloud 실행 결과는 루트 runner가 같은 모듈을 호출해 검증한 기록입니다.
공통 CBOW는 train만, 분류 모델 선택은 train/val만 사용합니다. 출력 경로가 이미 존재하면 덮어쓰지 않고 중단합니다.
다음 변수는 위 검사 명령과 같은 PowerShell 터미널에서 사용합니다.

```powershell
$ynatVocabArgs = @("--vocab", "$ynatInputs\vocab.tsv", "--pad-id", "0", "--unk-id", "1")
& $ynatPython -u -m ynat_modeling.train_cbow @ynatVocabArgs --train "$ynatInputs\ynat_inputs_train.npz" --out-dir "output\ynat_cbow_run"
```

CBOW가 정상 종료해 cbow_vectors.npz와 cbow_history.json을 저장한 뒤 분류 학습을 시작합니다.

```powershell
& $ynatPython -u -m ynat_modeling.train_models @ynatVocabArgs --train "$ynatInputs\ynat_inputs_train.npz" --valid "$ynatInputs\ynat_inputs_val.npz" --vectors "output\ynat_cbow_run\cbow_vectors.npz" --out-dir "output\ynat_models_run"
```

기본 시작값: CBOW 차원100, 윈도2, 부정후보5, power0.75, 5에포크, 배치128, Adam lr0.001.
분류: 최대20에포크, patience3, 배치64, Adam lr0.001, 기울기 클리핑5, seed42. 최적값이나 검증된 실행 시간은 아닙니다.
세 모델은 동일한 공통 벡터를 고정하고 분류기 초기값·에포크별 데이터 순서·설정 선택 기준을 맞춥니다. 조기 종료 에포크는 달라질 수 있습니다.

## 최종 평가

내부 검증으로 모델과 설정을 확정한 뒤에만 공식 Dev를 최종 평가합니다. Dev 결과로 다시 설정을 고르면 보류 평가의 의미가 달라집니다.

```powershell
& $ynatPython -u -m ynat_modeling.evaluate @ynatVocabArgs --train "$ynatInputs\ynat_inputs_train.npz" --valid "$ynatInputs\ynat_inputs_val.npz" --test "$ynatInputs\ynat_inputs_dev.npz" --vectors "output\ynat_cbow_run\cbow_vectors.npz" --checkpoints "output\ynat_models_run\A.npz" "output\ynat_models_run\B.npz" "output\ynat_models_run\C.npz" --output "output\ynat_models_run\final_metrics.json"
```

결과: 정확도, 7개 분야 Macro-F1, 분야별 Precision/Recall/F1, 혼동행렬과 처리 시간.
팀 전달에는 코드·실행 방법, 원본 사전/전처리 조건, 공통 벡터, A/B/C 체크포인트, 학습 로그와 실제 평가 결과를 포함합니다.

## 모델의 연결과 한계

- 공통: 원본 단어 ID로 직접 학습한 CBOW 벡터의 행을 조회합니다.
- A: PAD를 제외한 실제 벡터 합 / 실제 단어 수.
- B: TimeLSTM(stateful=False)에서 실제 마지막 단어의 상태를 선택합니다.
- C: 같은 LSTM의 마지막 유효 상태를 질의로 사용하고 PAD를 제외한 가중합을 만듭니다. 역전파에는 질의 경로도 포함합니다.
- 세 모델 모두 D차원 표현에 D→D(ReLU)→7 분류기를 연결합니다. B/C 은닉 차원도 D입니다.
- CBOW는 제목 경계를 넘지 않으며 완전한 주변 윈도를 만들 수 있는 위치만 학습합니다. 부정 후보는 train 빈도^0.75에서 PAD/정답을 제외하고 중복 없이 뽑습니다.
- 반복 ID의 기울기는 np.add.at으로 합산합니다. W_in/W_out을 학습하고 W_in을 분류 입력에 사용합니다.
- 제공된 README는 train의 UNK 빈도가 0이라고 보고합니다. 현재 기준 구현에서는 그 경우 UNK 벡터가 CBOW에서 학습되지 않고 초기값에 남습니다. 이번 입력 연결에서 희귀어 치환 등 전처리 규칙을 바꾸지는 않았습니다. 이 제약은 결과 해석에 포함하고, 후속 개선은 내부 검증으로 별도 비교해야 합니다.
- Attention 가중치는 모델의 가중합 비율이며 단어의 인과적 중요도를 입증하지 않습니다.
- 원본 입력 파일이 로컬에 있다는 확인과 GitHub에 백업됐다는 확인은 다릅니다. 원본 ZIP은 별도 recovery 브랜치에 있고, 이번 Cloud 학습 결과와 복원 입력은 로컬에 보존합니다.

참조: https://github.com/WegraLee/deep-learning-from-scratch-2/tree/master/ch04
참조: https://github.com/WegraLee/deep-learning-from-scratch-2/blob/master/common/time_layers.py


## 성능 개선 실험 — 2026-11-08

6개 후보 모두 기준 모델의 검증 Macro-F1을 넘지 못해 기존 B(LSTM), 학습률0.001, seed42, 15에포크 모델을 유지했습니다.

| 설정 | val 정확도 | val Macro-F1 | 기준 대비 |
| --- | ---: | ---: | ---: |
| 기준 B lr0.001 | 73.07% | 0.7097 | — |
| 단어 가림10% · UNK 고정 | 73.16% | 0.7045 | -0.0052 |
| 단어 가림25% · UNK 고정 | 72.15% | 0.6970 | -0.0127 |
| 단어 가림10% · UNK 학습 | 73.88% | 0.7052 | -0.0045 |
| 단어 가림25% · UNK 학습 | 71.96% | 0.6944 | -0.0152 |
| 학습률0.0005 | 71.45% | 0.6891 | -0.0206 |
| 학습률0.002 | 72.61% | 0.6999 | -0.0098 |

기준을 넘은 후보가 없어 추가 seed·A/C 확대·Dev 재평가는 실행하지 않았다.

[상세 실험 보고서](../output/ynat_learningrate_20261108_011943/report.html), [실험 결과 묶음](../output/ynat_learningrate_20261108_011943.zip), [선택 모델 경로](../output/ynat_learningrate_20261108_011943/model_locations.json)를 확인하세요. 기존 기준 실험은 위 기록과 기존 폴더에 보존했습니다.

`train_models.py`의 선택 옵션 `--word-dropout`은 train 배치의 실제 단어를 UNK로 가리며 기본값0입니다. `--train-unk`는 원본 CBOW를 유지하고 별도 UNK 벡터만 학습합니다. 기본값은 기존 방식이며 기존 체크포인트도 읽을 수 있습니다. 원본 입력/ID/분할은 수정하지 않습니다.

`python -m ynat_modeling.robustness_experiment --baseline-run <기준실행> --smoke-run <기준소량실행> --input-dir YNAT_전처리_확인자료/outputs --out-dir <새출력경로>`로 가림/UNK 실험을 재현합니다. `--grid learning-rate`는 학습률 두 값을 비교합니다. 이미 확인한 소량 검사 기록은 `--smoke-evidence <이전실험/smoke_reload.json>`으로 지정할 수 있으며 핵심 코드 해시가 일치해야 재사용합니다. 출력 폴더는 새 경로여야 합니다.

새 옵션/하위 호환을 포함한23개 테스트와 실제 학습/저장/재로딩/추론 확인이 통과했습니다. 이번 결과와 코드 변경은 현재 Cloud에 보존했으며 GitHub에 업로드하지 않았습니다.


## 원문 기반 개선 모델 실행 — 2026-11-09

공식 KLUE의 GUID와 원래 라벨을 모두 대조한 뒤 같은 train/val/Dev 소속을 유지했습니다. 새 파생 학습에서 중복·상충58건을 제외한41,052개 원문과 사회 제목 표기 변형695개를 사용했습니다. 독립적인 새 기사 추가는0건이며, 증강은 기존 기사의 글자·숫자를 유지한 별도 표현입니다. 원래 NPZ/사전/분할은 수정하지 않았습니다.

최종 모델은 문자2~5그램과 단어1~2그램 TF-IDF를 결합한 LinearSVC(C0.5, 사회 가중치1.5)입니다. TF-IDF는 학습에서만 맞추고, 전체/사회 검증F1을 기준으로9개 후보에서 선택했습니다. 선택 후 기존 공식 Dev에서 한 번 비교했습니다. 기존 LSTM B를 변경한 모델은 아닙니다.

| 지표 | 기존 B | 새 원문 분류기 |
| --- | ---: | ---: |
| 내부 검증 Macro-F1 | 0.7097 | 0.8354 |
| 공식 Dev 정확도 | 57.47% | 79.71% |
| 공식 Dev Macro-F1 | 0.5944 | 0.7964 |
| 공식 Dev 사회 재현율 | 42.34% | 75.36% |
| 공식 Dev 사회 F1 | 0.5334 | 0.8009 |

VS Code에서는 프로젝트 루트의 `run_ynat_text.py`를 열고 TITLES를 바꾸어 실행합니다. 이 파일은 추론만 합니다.

```bash
.venv/bin/python -B run_ynat_text.py
.venv/bin/python -B -m ynat_modeling.text_features --model-dir output/ynat_social_improvement_20261109/final_model --text "분류할 뉴스 제목"
```

출력 decision score는 보정된 확률이 아닙니다. 원문을 입력하며 이전 NPZ 입력용 predict 명령과 구분합니다. 최종 모델 경로는 `final_model/`이고, `selected_model/`은 최초8개 후보 선택 시점의 보존본입니다.

현재28개 검사(기존23+신규5), 저장 모델 재로딩, 원문4,568개 검증 예측 재현, 독립 추론 묶음 실행을 확인했습니다. 새 패키지 설치 없이 기존 Python3.13.9/NumPy2.3.5/SciPy1.16.3/scikit-learn1.7.2를 사용했습니다. [데이터 출처·중복·증강 검사](../output/ynat_social_improvement_20261109/prepared/data_audit.json), [외부 자료 검토](../output/ynat_social_improvement_20261109/additional_sources_review.json), [평가 전 선택 기록](../output/ynat_social_improvement_20261109/final_selection_before_dev.json)을 보존합니다. 원문은 KLUE-benchmark/KLUE의 CC-BY-SA-4.0 자료입니다.

원본 모델/입력은 보존했고 이번 변경과 결과는 로컬 미커밋입니다. GitHub에 업로드하지 않았습니다.
