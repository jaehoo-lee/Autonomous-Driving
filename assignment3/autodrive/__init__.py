"""과제 3 자율주행 패키지(제출 코드). env/를 import하지 않는다."""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # numpy 작은 행렬 계산이 다중 스레드로 수백 배 느려진다(2026-12-11 측정)
