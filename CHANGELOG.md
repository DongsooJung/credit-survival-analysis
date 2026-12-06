# Changelog

이 프로젝트는 [Keep a Changelog](https://keepachangelog.com/ko/1.1.0/) 형식과 [유의적 버전](https://semver.org/lang/ko/)을 따릅니다.

## [0.2.0] - 2026-12-03

### Added
- `AFTModel`: Weibull·Log-normal·Log-logistic 가속실패시간 모형 (해석적 그래디언트 MLE, 표준오차, 중앙생존시간·생존곡선 예측).
- `RSFModel`: 로그순위 분할 랜덤 생존 숲, OOB C-index, OOB 순열 변수중요도, 누적위험·생존곡선 예측.
  `y`는 `(durations, events)` 튜플, DataFrame, scikit-survival structured array 모두 허용.
- `CoxModel.check_proportional_hazards`: 척도화 Schoenfeld 잔차 기반 비례위험 검정 (rank/identity/log/km 시간변환).
- `CoxModel.schoenfeld_residuals`, `CoxModel.predict_survival_function` (Breslow 기저위험).
- `brier_score`, `integrated_brier_score`: IPCW Brier 점수. 사건 가중치는 좌극한 G(T_i−) 사용
  (같은 기록시간의 검열이 사건 가중치를 키우지 않음).
- `KaplanMeier.predict`: 임의 시점 생존확률.
- `SurvivalResult`에 `standard_errors`, `time_ratios`, `ancillary` 필드와 BIC 추가.
- `pyproject.toml` 패키징, ruff 린트, 커버리지 90% 게이트, sdist·wheel 빌드 검사 CI.
- lifelines 0.30 대조 기준값 회귀 테스트, 노트북 실행 결과와 검증 데이터 성능 비교.
- `publish.yml`: GitHub 릴리스 발행 시 테스트 → 태그·버전 일치 검사 → PyPI Trusted Publishing 배포.

### Changed
- `CoxModel` 표준오차를 BFGS 근사 역헤시안 대신 관측 정보행렬(해석적 헤시안)로 계산. lifelines와 소수 5자리까지 일치.
- `concordance_index`를 벡터화 (O(n²) 파이썬 이중 루프 제거). 동시간 사건 쌍은 비교에서 제외하고,
  같은 시간의 사건-검열 쌍은 사건이 먼저인 것으로 비교 (Harrell 정의, lifelines와 동일).
- `KaplanMeier.fit` 벡터화.
- 사건 지표는 0/1(또는 bool)만 허용. `0.5`·`2` 같은 값은 잘라내지 않고 거부 (Cox·AFT·RSF 공통).
- 공개 API를 `credit_surv` 최상위에서 import 가능하도록 정리.

### Removed
- `RSFModel.explain` (구현 없이 예외만 던지던 메서드). 해석은 `feature_importance()`를 사용.

## [0.1.0] - 2026-11-25

- 최초 공개: Kaplan-Meier, Cox PH(scipy), 합성 데이터, C-index.
