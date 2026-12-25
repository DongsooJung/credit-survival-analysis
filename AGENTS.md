# AGENTS.md — credit-survival-analysis

이 저장소에서 작업하는 모든 AI 에이전트(Claude Code, Codex, Gemini CLI, Cursor, OpenCode 등)와 외부 위임(Manus)은 이 파일의 규칙을 따른다.
상위 공용 원칙(역할 분담·안전 규칙)은 공용 멀티 에이전트 규칙서(Orca + Manus v2)를 압축해 아래 "멀티 에이전트 작업 규칙"에 실었고, **저장소 고유 규칙이 우선한다.**

## 저장소 한 줄 요약
- 한국 기업 신용위험 생존모형 라이브러리 — **numpy·scipy만으로** Cox PH, AFT, Random Survival Forest, C-index, IPCW Brier 구현.
- KED 반도체 가치사슬 **표본 구축 파이프라인**(`analysis/`)이 함께 있다 — 논문 3장(자료와 연구설계)·6장(생존모형) 직결.
- Python 3.11+ · 패키지 `credit_surv` (`src/credit_surv/`) · 공개 저장소 · 기본 브랜치 `main`.

## 디렉터리 지도
| 경로 | 역할 | 수정 |
|---|---|---|
| `src/credit_surv/` | 생존모형 라이브러리 — `models.py`(KM·Cox·AFT·RSF·C-index·IPCW Brier), `data_loader.py`(KED/DART 로더, 합성 패널) | 허용 |
| `analysis/` | KED 표본 구축 — `config.py`, `ksic_classifier.py`, `sample_flow.py`, `survival_panel.py`, `run_pipeline.py` | 허용 |
| `analysis/rules/semiconductor_value_chain_ksic_rules.csv` | KSIC 규칙표 47행 (코드·근거·승인자) | **내용 변경은 사용자 승인** |
| `analysis/docs/반도체 가치사슬 KSIC 규칙표 설명서 2026-12-09.md` | 판정 등급·경계 사례·`[실측 후 확정]` 항목 | 허용 (날짜 붙여 새 판) |
| `tests/` | pytest + unittest 스타일 테스트 (모형·파이프라인) | 허용 (동작 변경 시 필수) |
| `notebooks/01_credit_survival.ipynb` | 검증 데이터 성능 보고 | 재실행 시 출력 보존 |
| `docs/ARCHITECTURE.md`, `README.md`, `CHANGELOG.md`, `CITATION.cff` | 설계·사용 문서 | 허용 (동작 변경 시 함께 갱신) |
| `data/`, 원자료(KED 패널 등), `outputs/` | 비공개 원자료·산출물 | **커밋 금지** (원자료는 저장소 밖에서 `--raw`로 받는다) |

## 실행 · 검증 명령
```bash
pip install -e ".[dev]"                               # dev: pytest, pytest-cov, ruff, build, twine
ruff check src tests                                  # CI 1단계 — 반드시 통과
pytest --cov --cov-report=term-missing --cov-fail-under=90
python -m unittest tests.test_config tests.test_ksic_classifier tests.test_survival_panel \
    tests.test_sample_flow tests.test_run_pipeline   # analysis/ 단위 테스트만 빠르게
python -m analysis.run_pipeline --demo --censor-date 2022-06-30 --outdir outputs/demo
python -m build && twine check --strict dist/*        # 패키징 변경 시
```
- CI(`.github/workflows/ci.yml`): Python 3.11·3.12 매트릭스에서 ruff → pytest **커버리지 ≥90% 게이트** → 빌드·wheel 스모크 테스트. `publish.yml`은 GitHub Release 발행 시 PyPI 업로드(Trusted Publishing). **버전 올리기·릴리스·배포는 사용자 승인 후에만.**
- `lifelines`는 CI에 설치되지 않는다. `tests/test_models.py::LIFELINES_REF`의 고정값을 바꾸려면 lifelines 0.30으로 직접 재현한 근거를 남긴다.
- `analysis/run_pipeline.py` 원자료 실행은 `--raw <경로> --censor-date YYYY-MM-DD --ksic-version 10 --outdir outputs/ked`. 원자료 경로는 저장소 밖(사용자 환경)이며 커밋하지 않는다.
- 테스트는 네트워크를 타지 않는다.

## 코드 규칙
- Python ≥ 3.11. `ruff` 설정은 `pyproject.toml` 기준: line-length 100, target py311, select `E,F,W,I,B,UP` (ignore `UP007,UP045,B905`).
- **의존성 원칙**: 코어는 `numpy, pandas, scipy` 3개만. `analysis/`는 pandas·numpy만 쓴다. 선택 extras는 `parquet`(pyarrow), `viz`(matplotlib), `dev`. 새 의존성 추가는 사용자 확인.
- `src/credit_surv`(모형 라이브러리)와 `analysis/`(표본 구축 파이프라인)의 역할을 섞지 않는다. `analysis/`는 패널 생성·검증까지만 담당한다.
- 공개 API(`src/credit_surv/__init__.py` export) 시그니처 변경은 제안 후 사용자 확인.

## 데이터 · 시크릿
- KED·DART·NICE/KCB 등 **원자료는 비공개**다. 데이터 값·기업명·식별자를 코드·테스트·문서·보고에 붙여넣지 않는다. 테스트는 합성 패널(`load_synthetic_credit_panel`)과 더미 데이터만 사용한다.
- `.env`, 자격 증명, 인증서는 커밋·로그·보고에 남기지 않는다. 키 존재는 `[ -n "$VAR" ]`로만 확인.
- 산출물(`outputs/…`)은 날짜를 붙여 새로 만들고 기존 결과를 덮어쓰지 않는다.

## 방법론 · 수치 규율
- **`censor_date`는 반드시 명시한다.** 기본값 금지 — 생략 시 검열일이 관측 사건일 최댓값으로 당겨지는 함정을 `MissingCensorDateError`/`ConfigError`로 구조적으로 막는다(`analysis/config.py`).
- KSIC 개정판은 `9`, `10`, `11`만 허용. 규칙표 경로·개정판·경계 스위치는 `analysis/config.py` 한 곳에서만 고정한다. 스크립트마다 다른 규칙표를 쓰지 않는다.
- 표본 흐름은 `sample_flow`의 S0~S12 단계로만 보고한다(단계별 손실을 손으로 다시 세지 않는다). 생존 패널은 `(t0, t1]` start-stop 형식과 좌절단을 쓰고, 단일 duration으로 시간가변 Cox를 흉내내지 않는다.
- 표본 수·기업 수·사건 수·생존기간 수치는 **출처 파일과 커밋·실행 로그**와 함께 제시한다. 표·본문·초록 수치가 어긋나면 고치지 말고 "표 N vs 본문 M"으로 보고한다.
- 출처가 확인되지 않은 문헌·수치는 지어내지 않는다. KSIC 판정의 `[실측 후 확정]` 9건은 확정 전까지 확정처럼 쓰지 않는다.
- 사건(폐업) 정의는 KED 상태 코드표가 확보된 뒤 `sample_flow` S10에서 확정한다 — 임의로 정하지 않는다.

## Git · PR
- 기본 브랜치 `main`. 브랜치 이름은 `docs/…`, `feat/…`, `fix/…`, `test/…` 형식. 커밋은 Conventional Commits(`feat:`, `fix:`, `docs:`, `test(scope):`, `chore:`), 본문에 실행한 검증 결과를 적는다.
- 동작 변경 시 `CHANGELOG.md`(Keep a Changelog + SemVer)와 `README.md` 구현 현황 표를 갱신한다.
- **사용자 승인 없이 `git push`, PR 생성·머지, 릴리스·PyPI 배포 금지.**
- PR 본문에는 변경 요약 / 검증(명령과 결과, 미실행은 "미실행") / 남은 리스크를 적는다.

## 멀티 에이전트 작업 규칙 (Orca)
| 에이전트 (Orca ID) | 이 저장소에서 맡기는 일 |
|---|---|
| Claude Code (`claude`) — 조정자 | 작업 분해, 최종 리뷰, 머지 판단, 커밋·PR 준비(사용자 승인 후) |
| Codex (`codex`) — 분석 워커 | 생존모형·표본 구축 구현, 테스트, 디버깅, 리팩터링 |
| Gemini CLI (`gemini`) — 문서 워커 | 규칙표 설명서·README·CHANGELOG 대조, 긴 문서 요약·교정 |
| Grok·Cursor·OpenCode | 트렌드 검토(Grok), 빠른 패치(Cursor/OpenCode). 민감 계정·결제·외부 발신 금지 |
| Manus (MCP `manus`, `target=sandbox`) | 외부 자료·학술 동향 조사만. 저장소 내 검색·수정·원자료 확인에는 호출하지 않는다(크레딧 보호) |

- 동시 작업 시 워커마다 **별도 `git worktree`**를 쓰고, 같은 파일을 두 워커가 동시에 고치지 않는다. 원자료·캐시·`.env` 사본을 공유하지 않는다.
- 위임 양식: `[목표]` 한 문장 / `[범위]` 허용 경로 / `[금지]` 금지 행위 / `[검증]` 실행 명령·통과 기준 / `[종료 조건]`.
- 보고 양식: `결론` / `수정 파일` / `실행한 검증: 명령 → 결과` / `남은 리스크·확인 필요`.
- 권한 프롬프트·결제·본인인증을 에이전트가 대신 승인하지 않는다. `MANUS.md`·`AGENTS.md`는 위임 시 첨부될 수 있으므로 여기에 비밀값을 적지 않는다.

## 참고 문서
- `README.md` — 구현 현황, lifelines 대조 검증표
- `analysis/README.md` — KED 표본 구축 파이프라인, 실행·테스트 명령
- `docs/ARCHITECTURE.md` — 모형 비교·평가 지표
- `SECURITY.md` — 취약점 신고 절차(공개 이슈 금지)
