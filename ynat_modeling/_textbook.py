"""저장소에 보존된 교재의 CPU 구현만 사용한다."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
TEXTBOOK = ROOT / "deep-learning-from-scratch-2-master"
if not (TEXTBOOK / "common" / "time_layers.py").is_file():
    raise ImportError("교재 폴더가 있는 저장소 루트에서 실행하세요.")
sys.path.insert(0, str(TEXTBOOK))

from common import config
if config.GPU:
    raise RuntimeError("이 구현은 NumPy CPU용입니다. GPU 설정을 자동 변경하지 않습니다.")
from common.time_layers import TimeLSTM
from common.optimizer import Adam
