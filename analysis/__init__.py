"""KED 기업 생존분석 파이프라인 (논문 analysis/ 폴더).

`credit-survival` 패키지(src/credit_surv)는 생존모형 라이브러리로 두고,
표본 구축·KSIC 분류·패널 변환은 이 폴더에서 담당한다.

모듈:
    config            설정(검열일 필수, KSIC 규칙표 경로)
    ksic_classifier   반도체 가치사슬 KSIC 분류기
    sample_flow       13단계 표본 흐름표 집계
    survival_panel    start-stop(시간가변) 패널 변환
    run_pipeline      통합 실행 엔트리포인트
"""

__version__ = "0.1.0"
