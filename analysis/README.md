# analysis/ — KED 반도체 가치사슬 분석 골격

논문 3장(자료와 연구설계)과 6장(생존모형)의 **표본 구축 파이프라인**이다.
`src/credit_surv`(생존모형 라이브러리)와 역할을 분리했다. 의존성은 pandas·numpy 만 쓴다.

## 무엇을 하는가

| 모듈 | 역할 | 막는 실수 |
|---|---|---|
| `config.py` | 검열일·규칙표 경로·개정판·경계 스위치 | `censor_date` 생략 → 검열일이 사건일 최댓값으로 당겨짐 |
| `ksic_classifier.py` | KSIC 정규화(2~5자리)·가치사슬 판정·미분류 집계 | 업종 열 부재 시 필터 무통과, 코드 재사용 오판 |
| `sample_flow.py` | S0~S12 13단계 표본 흐름표 | 단계별 손실을 손으로 다시 세는 일 |
| `survival_panel.py` | (t0, t1] start-stop 패널, 좌절단 | 단일 duration 만으로 시간가변 Cox 를 흉내내는 일 |
| `run_pipeline.py` | 더미/원자료 통합 실행 | 실행마다 다른 규칙표를 쓰는 일 |

## 실행

```bash
python -m analysis.run_pipeline --demo --censor-date 2022-06-30 --outdir outputs/demo

python -m analysis.run_pipeline --raw "D:/KED/ked_panel.csv" \
    --censor-date 2022-06-30 --ksic-version 10 --outdir outputs/ked
```

원자료 최소 열: `firm_id`, `ksic_code` / 선택: `ksic_version`, `obs_start`, `obs_end`, `closure_date`, `obs_year`

## 테스트

```bash
python -m unittest tests.test_config tests.test_ksic_classifier \
    tests.test_survival_panel tests.test_sample_flow tests.test_run_pipeline
```

`tests/test_models.py` 는 패키지 모형 테스트(pytest 필요)라 위 목록에서 뺐다.

## 규칙표·설명서

- `rules/semiconductor_value_chain_ksic_rules.csv` — 47행, 코드·근거·승인자 열 포함
- `docs/반도체 가치사슬 KSIC 규칙표 설명서 2026-12-09.md` — 판정 등급, KSIC 개정 매핑,
  경계 사례 10건, 실측 절차, `[실측 후 확정]` 9건

## 아직 없는 것

- start–stop Cox 적합(군집 robust SE 포함)은 `credit-survival` v0.3.0 확장 대상이다.
  이 폴더는 **패널 생성·검증**까지만 담당한다.
- 사건(폐업) 정의는 KED 원자료의 상태 코드표가 확보된 뒤 `sample_flow` S10 에서 확정한다.
