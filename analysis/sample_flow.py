"""13단계 표본 흐름표 자동 집계.

`downloads/KED 표본 흐름표 골격 2026-12-08.csv` 의 S0~S12 단계를 그대로 코드로
옮기고, 각 단계의 기업 수·관측치 수·사건 수를 기록한다. 단계마다 '무엇을
걸러냈는지'를 사유 코드로 남기므로, 3장 표 3-1(표본 흐름도)을 손으로 다시
세지 않아도 된다.

원칙
----
* 모든 단계는 **누적 감소**해야 한다. 늘어나면 어딘가에서 중복 결합이 일어난
  것이므로 예외를 낸다(조인 폭발 점검).
* 제외 사유는 코드로 고정한다(``EXCLUSION_REASONS``). 사유별 건수가 곧 논문 표다.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd


class SampleFlowError(ValueError):
    """표본 흐름 집계 오류."""


EXCLUSION_REASONS: dict[str, str] = {
    "DUP": "식별자+시점 중복",
    "PER": "분석기간 외",
    "TYPE": "기업 유형(법인/개인) 제외",
    "IND": "반도체 가치사슬 비해당(비교군 이동)",
    "PEER": "비교군 표집 제외",
    "GEO": "위치 결측·지오코딩 실패",
    "FIN": "재무정보 무효(자산 0·결측 등)",
    "MISS": "주요 변수 결측·이상치",
    "EVT": "사건 정의 불가(폐업≠관측소실 미판정)",
    "RQ": "RQ별 요구 변수 결측",
    "SRC": "원자료 읽기 실패",
}


@dataclass(frozen=True)
class Stage:
    stage_id: str
    name: str
    description: str
    rule: str


STAGES: tuple[Stage, ...] = (
    Stage("S0", "KED 원자료 수령", "제공 파일 전체 목록화(파일명·크기·SHA256·행수·열수)",
          "원본 불변·읽기 전용·해시 기록"),
    Stage("S1", "형식·인코딩 정규화", "인코딩·구분자·컬럼명 통일, 전각문자·공백 정리",
          "원본 보존, 파생본만 수정"),
    Stage("S2", "중복 제거", "식별자+시점 기준 완전·부분 중복 제거",
          "(firm_id, obs_year[, obs_month]) 유일성"),
    Stage("S3", "기간 필터", "분석기간 확정 후 관측연도·기준월 제한",
          "기간 규칙은 config 의 분석기간 설정으로 고정"),
    Stage("S4", "기업 유형 필터", "법인/개인기업 포함 범위 결정",
          "포함 여부는 표본규칙 S4 로 확정"),
    Stage("S5", "반도체 가치사슬 필터", "KSIC 규칙표로 구간 부여 후 '해당' 기업 선별",
          "rules/ 규칙표 + ksic_classifier"),
    Stage("S6", "비교군 구성", "동일 2자리(26) 내 비반도체 또는 전국 제조업(C)",
          "peer_group 열 사용"),
    Stage("S7", "위치정보 유효", "주소/좌표 존재·지오코딩 성공 여부",
          "허용 정확도 등급(동 단위 이상) 확정 필요"),
    Stage("S8", "재무정보 유효", "자산>0, 매출 정의 가능, 결산월 확인",
          "assets 결측·0 제외, fiscal_year 결측 제외"),
    Stage("S9", "결측·이상치 처리", "결측률 보고, 상하위 1% winsorize",
          "완전사례 분석 + 다중대체 민감도"),
    Stage("S10", "사건 정의 가능 표본", "폐업일·상태코드로 event/duration 산출 가능 기업만 유지",
          "폐업≠관측소실 규칙 확정 필요"),
    Stage("S11", "RQ별 분석표본 확정", "RQ1/RQ2/RQ3 각 유효표본 고정",
          "RQ별 in_analysis 플래그 분리 저장"),
    Stage("S12", "'65,3309' 대사", "신청서 원문 수치와 실측값 대조",
          "원문 보존, 논문에는 실측값만 기재"),
)

STAGE_INDEX: dict[str, Stage] = {stage.stage_id: stage for stage in STAGES}


@dataclass
class FlowRecord:
    stage_id: str
    stage_name: str
    n_firms: int | None
    n_obs: int | None
    n_events: int | None
    excluded_firms: int | None = None
    excluded_obs: int | None = None
    reason_code: str = ""
    note: str = ""


@dataclass
class SampleFlow:
    """단계별 표본 수 기록기.

    사용 예::

        flow = SampleFlow(id_col="firm_id", event_col="event")
        flow.record("S0", raw)
        clean, _ = flow.apply_filter("S2", raw, ~raw.duplicated(["firm_id", "obs_year"]), "DUP")
    """

    id_col: str = "firm_id"
    event_col: str = "event"
    records: list[FlowRecord] = field(default_factory=list)
    logger: logging.Logger = field(default_factory=lambda: logging.getLogger(__name__))

    # ------------------------------------------------------------------ counting
    def _counts(self, df: pd.DataFrame) -> tuple[int, int, int | None]:
        if self.id_col in df.columns:
            n_firms = int(df[self.id_col].nunique(dropna=True))
        else:
            n_firms = int(len(df))
        n_obs = int(len(df))
        n_events = (
            int(pd.to_numeric(df[self.event_col], errors="coerce").fillna(0).sum())
            if self.event_col in df.columns
            else None
        )
        return n_firms, n_obs, n_events

    # ------------------------------------------------------------------ recording
    def record(
        self,
        stage_id: str,
        df: pd.DataFrame | None = None,
        *,
        n_firms: int | None = None,
        n_obs: int | None = None,
        n_events: int | None = None,
        excluded: tuple[int, int] | None = None,
        reason_code: str = "",
        note: str = "",
    ) -> FlowRecord:
        if stage_id not in STAGE_INDEX:
            raise SampleFlowError(f"알 수 없는 단계: {stage_id}")
        if df is not None:
            n_firms, n_obs, n_events = self._counts(df)
        if n_obs is None and n_firms is None:
            raise SampleFlowError(f"{stage_id}: df 또는 n_firms/n_obs 가 필요합니다.")
        if reason_code and reason_code not in EXCLUSION_REASONS:
            raise SampleFlowError(f"알 수 없는 제외 사유 코드: {reason_code}")
        rec = FlowRecord(
            stage_id=stage_id,
            stage_name=STAGE_INDEX[stage_id].name,
            n_firms=n_firms,
            n_obs=n_obs,
            n_events=n_events,
            excluded_firms=None if excluded is None else excluded[0],
            excluded_obs=None if excluded is None else excluded[1],
            reason_code=reason_code,
            note=note or STAGE_INDEX[stage_id].rule,
        )
        self.records.append(rec)
        self.logger.info(
            "%s %s: 기업 %s / 관측 %s / 사건 %s %s",
            rec.stage_id,
            rec.stage_name,
            rec.n_firms,
            rec.n_obs,
            rec.n_events,
            f"(제외 {rec.excluded_obs}건, {rec.reason_code})" if rec.excluded_obs else "",
        )
        return rec

    def apply_filter(
        self,
        stage_id: str,
        df: pd.DataFrame,
        keep_mask: pd.Series,
        reason_code: str,
        *,
        note: str = "",
    ) -> pd.DataFrame:
        """mask 로 거른 뒤 단계 수를 기록하고 걸러진 DataFrame 을 반환한다."""
        if len(keep_mask) != len(df):
            raise SampleFlowError("keep_mask 길이가 df 와 다릅니다.")
        kept = df.loc[keep_mask.fillna(False)].reset_index(drop=True)
        removed = df.loc[~keep_mask.fillna(False)].reset_index(drop=True)
        _, removed_obs, _ = self._counts(removed) if len(removed) else (0, 0, None)
        removed_firms = (
            int(removed[self.id_col].nunique(dropna=True))
            if self.id_col in removed.columns
            else len(removed)
        )
        self.record(
            stage_id,
            kept,
            excluded=(removed_firms, removed_obs),
            reason_code=reason_code,
            note=note,
        )
        return kept

    # ------------------------------------------------------------------ output
    def frame(self) -> pd.DataFrame:
        rows = [
            {
                "단계ID": r.stage_id,
                "단계명": r.stage_name,
                "기업 수": r.n_firms,
                "관측치 수": r.n_obs,
                "사건 수": r.n_events,
                "제외 기업 수": r.excluded_firms,
                "제외 관측치 수": r.excluded_obs,
                "제외 사유": r.reason_code,
                "비고": r.note,
            }
            for r in self.records
        ]
        return pd.DataFrame(rows)

    def latest(self, stage_id: str) -> FlowRecord:
        for rec in reversed(self.records):
            if rec.stage_id == stage_id:
                return rec
        raise SampleFlowError(f"{stage_id} 기록이 없습니다.")

    def validate(self) -> None:
        """누적 감소·사건 수 감소를 검사한다."""
        prev: FlowRecord | None = None
        for rec in self.records:
            if prev is not None:
                if (
                    prev.n_firms is not None
                    and rec.n_firms is not None
                    and rec.n_firms > prev.n_firms
                ):
                    raise SampleFlowError(
                        f"{rec.stage_id}: 기업 수가 증가했습니다({prev.n_firms}→{rec.n_firms}). "
                        "중복 결합(조인 폭발)을 확인하세요."
                    )
                if prev.n_obs is not None and rec.n_obs is not None and rec.n_obs > prev.n_obs:
                    raise SampleFlowError(
                        f"{rec.stage_id}: 관측치 수가 증가했습니다({prev.n_obs}→{rec.n_obs})."
                    )
                if (
                    prev.n_events is not None
                    and rec.n_events is not None
                    and rec.n_events > prev.n_events
                ):
                    raise SampleFlowError(
                        f"{rec.stage_id}: 사건 수가 증가했습니다({prev.n_events}→{rec.n_events})."
                    )
            prev = rec

    def to_csv(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.frame().to_csv(path, index=False, encoding="utf-8-sig")
        return path

    def to_markdown(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame = self.frame()
        header = (
            f"| {'단계':<4} | {'단계명':<20} | {'기업':>8} | {'관측치':>9} | "
            f"{'사건':>7} | {'제외(관측)':>10} | 사유 |"
        )
        lines = [header, "|" + "-" * 6 + "|" + "-" * 22 + "|" + "-" * 10 + "|"
                 + "-" * 11 + "|" + "-" * 9 + "|" + "-" * 12 + "|" + "-" * 6 + "|"]
        for _, row in frame.iterrows():
            def fmt(value: object) -> str:
                if value is None or (isinstance(value, float) and pd.isna(value)):
                    return "-"
                return f"{value:,}" if isinstance(value, (int, float)) else str(value)

            lines.append(
                f"| {row['단계ID']:<4} | {row['단계명']:<20} | {fmt(row['기업 수']):>8} | "
                f"{fmt(row['관측치 수']):>9} | {fmt(row['사건 수']):>7} | "
                f"{fmt(row['제외 관측치 수']):>10} | {row['제외 사유'] or '-'} |"
            )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def log_summary(self) -> str:
        if not self.records:
            return "표본 흐름 기록 없음"
        first, last = self.records[0], self.records[-1]
        return (
            f"{first.stage_id} {first.n_obs:,}관측 → {last.stage_id} {last.n_obs:,}관측 "
            f"(기업 {first.n_firms:,}→{last.n_firms:,})"
        )
