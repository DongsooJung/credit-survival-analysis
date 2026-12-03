"""
Credit Survival Analysis

한국 기업의 신용위험을 생존분석(Survival Analysis)으로 모형화한다.

타깃 사건(Event):
    - 부도(default): 회생/파산/대출원리금 90일 이상 연체
    - 신용등급 하락: BBB- → BB+ 등 투기등급 진입
    - 폐업/청산

추정 방법 (numpy·scipy 직접 구현):
    1. Kaplan-Meier        - 비모수 생존함수
    2. Cox Proportional Hazards - 준모수 회귀 + Schoenfeld 비례위험 검정
    3. AFT (Accelerated Failure Time) - Weibull / log-normal / log-logistic
    4. Random Survival Forest (RSF) - 로그순위 분할, OOB C-index, 순열 중요도
    (로드맵) DeepSurv, 공간 frailty

데이터 소스:
    - DART 재무제표
    - 한국기업데이터(KED) 신용평가
    - KIS-Value
    - 통계청 기업통계

이론:
    - Cox (1972): Regression models and life-tables
    - Ishwaran et al. (2008): Random Survival Forest
    - Katzman et al. (2018): DeepSurv
"""

__version__ = "0.2.0"
__author__ = "Dongsoo Jung"
__email__ = "jds068888@gmail.com"

from credit_surv.data_loader import (  # noqa: E402
    load_credit_panel,
    load_synthetic_credit_panel,
    to_survival_format,
)
from credit_surv.models import (  # noqa: E402
    AFTModel,
    CoxModel,
    KaplanMeier,
    RSFModel,
    SurvivalResult,
    brier_score,
    compare_survival_models,
    concordance_index,
    integrated_brier_score,
)

__all__ = [
    "AFTModel",
    "CoxModel",
    "KaplanMeier",
    "RSFModel",
    "SurvivalResult",
    "brier_score",
    "compare_survival_models",
    "concordance_index",
    "integrated_brier_score",
    "load_credit_panel",
    "load_synthetic_credit_panel",
    "to_survival_format",
]
