"""통합 실행 엔트리포인트.

사용법::

    # 1) 더미자료로 전체 경로 점검(원자료 없이 실행)
    python -m analysis.run_pipeline --demo --censor-date 2022-06-30

    # 2) KED 원자료 CSV 로 실행
    python -m analysis.run_pipeline \
        --raw "D:/KED/ked_panel.csv" \
        --censor-date 2022-06-30 \
        --ksic-version 10 \
        --outdir outputs/ked_2022

원자료에서 요구하는 최소 열:
    firm_id, ksic_code
선택 열:
    ksic_version, obs_start, obs_end, closure_date, obs_year

``--raw`` 실행은 원본을 수정하지 않고, 산출물만 outdir 에 쓴다.
사건(폐업) 판정이 불가능한 자료라면 패널 단계는 건너뛰고 그 사실을 로그에 남긴다.
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys
from pathlib import Path

import pandas as pd

from .config import (
    DEFAULT_RULE_PATH,
    ConfigError,
    MissingCensorDateError,
    PipelineConfig,
    parse_date,
)
from .ksic_classifier import (
    KsicClassifierError,
    RuleTable,
    classify_frame,
    filter_semiconductor,
    summarize_classification,
)
from .sample_flow import SampleFlow, SampleFlowError
from .survival_panel import (
    SurvivalPanelError,
    build_start_stop_panel,
    validate_start_stop,
)

LOGGER = logging.getLogger("analysis")


# --------------------------------------------------------------------------- demo
def build_demo_firms() -> pd.DataFrame:
    """경계 사례를 모두 포함한 더미 기업 20개.

    실제 값이 아니라 코드 경로 검증용이다(기업명·재무수치 없음).
    """
    records = [
        # firm_id, code, version, start, end, closure
        ("D001", "26111", "10", "2019-01-01", "2022-06-30", None),
        ("D002", "26112", "10", "2020-03-01", "2022-06-30", "2021-08-15"),
        ("D003", "26110", "9", "2018-01-01", "2022-06-30", None),
        ("D004", "2612", "10", "2019-07-01", "2022-06-30", None),
        ("D005", "26121", "10", "2019-01-01", "2022-06-30", None),
        ("D006", "26129", "10", "2020-01-01", "2022-06-30", "2022-06-30"),
        ("D007", "29271", "10", "2018-05-01", "2022-06-30", None),
        ("D008", "29272", "11", "2019-01-01", "2022-06-30", None),
        ("D009", "2927", "10", "2020-01-01", "2022-06-30", None),
        ("D010", "27212", "10", "2019-01-01", "2022-06-30", None),
        ("D011", "26224", "10", "2019-01-01", "2022-06-30", None),
        ("D012", "26221", "10", "2019-01-01", "2022-06-30", None),
        ("D013", "26292", "10", "2019-01-01", "2022-06-30", None),
        ("D014", "26292", "11", "2019-01-01", "2022-06-30", None),
        ("D015", "20129", "10", "2019-01-01", "2022-06-30", None),
        ("D016", "46522", "10", "2019-01-01", "2022-06-30", None),
        ("D017", "26310", "10", "2019-01-01", "2022-06-30", None),
        ("D018", "26", "10", "2019-01-01", "2022-06-30", None),
        ("D019", "99999", "10", "2019-01-01", "2022-06-30", None),
        ("D020", "", "10", "2019-01-01", "2022-06-30", None),
        ("D021", "C2611", "10", "2020-06-01", "2022-06-30", "2020-06-01"),
        ("D022", "2611.2", "10", "2020-01-01", "2022-06-30", None),
    ]
    df = pd.DataFrame(
        records,
        columns=["firm_id", "ksic_code", "ksic_version", "obs_start", "obs_end", "closure_date"],
    )
    return df


def build_demo_covariates() -> pd.DataFrame:
    """연도별 시간가변 공변량 더미(자산 규모·부채비율)."""
    rows = []
    for firm_no in range(1, 23):
        firm_id = f"D{firm_no:03d}"
        for year in range(2018, 2023):
            rows.append(
                {
                    "firm_id": firm_id,
                    "obs_year": year,
                    "log_assets": 10.0 + 0.1 * firm_no + 0.05 * (year - 2018),
                    "debt_ratio": 0.4 + 0.01 * (firm_no % 7) - 0.01 * (year - 2018),
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- io
def read_raw(path: Path, encoding: str | None = None) -> pd.DataFrame:
    """원자료 CSV 읽기. 인코딩은 utf-8-sig → cp949 순으로 시도한다."""
    if not path.exists():
        raise FileNotFoundError(f"원자료를 찾을 수 없습니다: {path}")
    encodings = [encoding] if encoding else ["utf-8-sig", "cp949", "euc-kr"]
    last_error: Exception | None = None
    for enc in encodings:
        try:
            df = pd.read_csv(path, dtype=str, encoding=enc, skip_blank_lines=True)
            LOGGER.info("원자료 읽기 성공: %s (encoding=%s, %d행)", path.name, enc, len(df))
            return df
        except UnicodeDecodeError as exc:  # 다음 인코딩 시도
            last_error = exc
        except pd.errors.ParserError as exc:
            last_error = exc
    raise ConfigError(f"원자료를 읽지 못했습니다({path}): {last_error}")


def _add_event_flag(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "event" not in out.columns:
        if "closure_date" in out.columns:
            out["event"] = pd.to_datetime(out["closure_date"], errors="coerce").notna().astype(int)
        else:
            out["event"] = 0
    return out


# --------------------------------------------------------------------------- pipeline
def run_pipeline(
    config: PipelineConfig,
    *,
    raw_path: Path | None = None,
    demo: bool = False,
    logger: logging.Logger | None = None,
) -> dict[str, object]:
    """분류 → 표본 흐름 → start-stop 패널을 실행하고 산출물을 쓴다."""
    log = logger or LOGGER
    log.info("설정: %s", config.describe())
    outdir = config.ensure_output_dir()
    rule_path = config.check_rule_file()
    table = RuleTable.load(rule_path)
    log.info("규칙표: %s (%d행, 모호 코드 %d개)", rule_path.name, len(table.rules),
             len(table.ambiguous_codes))

    if demo:
        firms = build_demo_firms()
        covariates = build_demo_covariates()
        log.info("더미 기업 %d건으로 실행", len(firms))
    else:
        if raw_path is None:
            raise ConfigError("--raw 경로 또는 --demo 중 하나가 필요합니다.")
        firms = read_raw(Path(raw_path))
        covariates = None
        if "firm_id" not in firms.columns or "ksic_code" not in firms.columns:
            raise ConfigError(
                "원자료에 'firm_id', 'ksic_code' 열이 필요합니다. "
                f"현재 열: {list(firms.columns)[:20]}"
            )

    firms = _add_event_flag(firms)
    classified = classify_frame(
        firms,
        table,
        default_version=config.default_ksic_version,
        include_led=config.include_led,
        include_candidates=config.include_candidates,
        min_code_level=config.min_code_level,
        on_invalid="error" if config.strict_unknown else "label",
    )
    summary = summarize_classification(classified)
    log.info(
        "분류: 반도체 %d / 미분류 %d (%.1f%%)",
        summary["n_semiconductor"],
        summary["n_unclassified"],
        100 * float(summary["unclassified_rate"]),
    )

    flow = SampleFlow(id_col="firm_id", event_col="event", logger=log)
    flow.record("S0", firms, note="원자료 수령(원본 불변)")
    if "firm_id" in firms.columns:
        dup_mask = firms.duplicated(subset=["firm_id"], keep="first")
        if bool(dup_mask.any()):
            firms = flow.apply_filter("S2", firms, ~dup_mask, "DUP")
            classified = classified.loc[~dup_mask.to_numpy()].reset_index(drop=True)
    flow.record("S5", classified, note="KSIC 가치사슬 판정(제외는 비교군으로 보존)")
    semi = classified[classified["is_semiconductor"] == 1].reset_index(drop=True)
    flow.record("S6", semi, note="비교군은 peer_group 열로 분리 보존")
    if "closure_date" in firms.columns:
        event_known = pd.to_datetime(semi["closure_date"], errors="coerce").notna()
        censored = semi["event"].eq(0)
        definable = semi[event_known | censored].reset_index(drop=True)
        flow.record("S10", definable, note="폐업일 존재 또는 검열(미발생)")
    flow.validate()
    flow.to_csv(outdir / "sample_flow.csv")
    flow.to_markdown(outdir / "sample_flow.md")

    panel_summary: dict[str, object] | None = None
    panel: pd.DataFrame | None = None
    required_panel = {"firm_id", "obs_start"}
    if required_panel.issubset(firms.columns):
        try:
            panel = build_start_stop_panel(
                semi,
                covariates=covariates,
                censor_date=config.censor_date,
                covariate_year_col="obs_year",
            )
            panel_summary = validate_start_stop(panel, censor_date=config.censor_date)
            panel.to_csv(outdir / "survival_panel.csv", index=False, encoding="utf-8-sig")
            log.info("start-stop 패널: %s", panel_summary)
        except SurvivalPanelError as exc:
            log.error("패널 생성 실패: %s", exc)
            panel_summary = {"error": str(exc)}
    else:
        log.warning("obs_start 열이 없어 start-stop 패널을 건너뜁니다.")
        panel_summary = {"skipped": "obs_start 열 없음"}

    classified.to_csv(outdir / "ksic_classified.csv", index=False, encoding="utf-8-sig")
    firms.to_csv(outdir / "firms_input.csv", index=False, encoding="utf-8-sig")

    log_path = outdir / "run_log.txt"
    log_path.write_text(
        "\n".join(
            [
                f"실행시각: {dt.datetime.now().isoformat(timespec='seconds')}",
                f"설정: {config.describe()}",
                f"규칙표: {rule_path}",
                f"분류요약: {summary}",
                f"표본흐름: {flow.log_summary()}",
                f"패널요약: {panel_summary}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "config": config.describe(),
        "classification": summary,
        "sample_flow": flow.frame(),
        "panel": panel_summary,
        "outputs": sorted(p.name for p in outdir.glob("*")),
        "panel_rows": 0 if panel is None else len(panel),
    }


# --------------------------------------------------------------------------- cli
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="KED 반도체 가치사슬 분석 파이프라인(골격)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="더미자료로 전체 경로 점검")
    source.add_argument("--raw", type=Path, help="KED 원자료 CSV 경로")
    parser.add_argument("--censor-date", required=True,
                        help="우측검열 기준일 YYYY-MM-DD (예: 2022-06-30)")
    parser.add_argument("--ksic-version", default="10", choices=["9", "10", "11"],
                        help="자료에 개정판 열이 없을 때 적용할 KSIC 개정판")
    parser.add_argument("--rules", type=Path, default=DEFAULT_RULE_PATH)
    parser.add_argument("--outdir", type=Path, default=Path("outputs"))
    parser.add_argument("--include-led", action="store_true", help="LED(26121) 포함")
    parser.add_argument("--include-candidates", action="store_true",
                        help="경계 후보 코드(소재·검사장비·기판·유통) 잠정 포함")
    parser.add_argument("--strict-unknown", action="store_true",
                        help="형식 오류 코드가 있으면 예외")
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    try:
        config = PipelineConfig(
            censor_date=parse_date(args.censor_date, field_name="censor_date"),
            rule_path=args.rules,
            output_dir=args.outdir,
            default_ksic_version=args.ksic_version,
            include_led=args.include_led,
            include_candidates=args.include_candidates,
            strict_unknown=args.strict_unknown,
        )
        result = run_pipeline(config, raw_path=args.raw, demo=args.demo)
    except (ConfigError, KsicClassifierError, SampleFlowError, SurvivalPanelError) as exc:
        print(f"[중단] {exc}", file=sys.stderr)
        return 2
    print("\n=== 실행 결과 ===")
    print(f"반도체 코어: {result['classification']['n_semiconductor']}행")
    print(f"미분류: {result['classification']['n_unclassified']}행 "
          f"({result['classification']['unclassified_rate']:.1%})")
    print(f"표본 흐름: {result['sample_flow'].shape[0]}단계 기록")
    print(f"start-stop 패널: {result['panel_rows']}행")
    print(f"산출물: {result['outputs']}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
