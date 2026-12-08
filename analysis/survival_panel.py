"""생존분석용 start-stop(시간가변) 패널 변환.

credit-survival 0.2.0 은 단일 duration/event 만 지원하고 start-stop Cox 는
아직 없다(감사 결과). 논문 6장 주모형은 시간가변 공변량을 쓰는 Cox 이므로,
분석 폴더에서 (t0, t1] 구간 패널을 먼저 만든다.

설계 원칙
---------
1. ``censor_date`` 는 필수다. None 이면 ``MissingCensorDateError``.
   패키지 ``to_survival_format(censor_date=None)`` 은 검열일을 '관측된 사건일의
   최댓값'으로 당겨 쓰므로, 그 동작을 이 모듈에서는 허용하지 않는다.
2. 좌절단은 구간 시작(t0)으로 자연히 처리한다. 자료 시작 이전 설립 기업도
   t0 = 관측 시작일로 위험집합에 들어온다.
3. 사건은 사건일을 포함한 구간에서만 1 이다. 사건 이후 구간은 만들지 않는다.
4. 조용한 행 제거를 하지 않는다. 0일 구간·결측 시작일은 사유별로 세어 report 에 남긴다.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import pandas as pd


class SurvivalPanelError(ValueError):
    """패널 변환 오류의 공통 부모."""


class MissingCensorDateError(SurvivalPanelError):
    """검열일 미지정. (패키지 함정 2 방지)"""


def _ensure_date(value: object, *, field: str) -> dt.date:
    if value is None or value == "":
        raise MissingCensorDateError(f"{field} 를 반드시 지정해야 합니다.")
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    try:
        parsed = pd.Timestamp(str(value))
    except (TypeError, ValueError) as exc:
        raise SurvivalPanelError(f"{field}='{value}' 를 날짜로 읽을 수 없습니다.") from exc
    if pd.isna(parsed):
        raise SurvivalPanelError(f"{field}='{value}' 가 결측입니다.")
    return parsed.date()


def _to_date_series(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce").dt.date


def to_survival_format_explicit(
    df: pd.DataFrame,
    *,
    id_col: str = "firm_id",
    start_col: str = "obs_start",
    event_date_col: str | None = "closure_date",
    censor_date: dt.date | str | None = None,
) -> pd.DataFrame:
    """기업 단위 (duration, event) 표로 바꾼다. 검열일 명시 필수.

    사건일이 없거나 검열일보다 늦으면 우측검열(event=0)로 두고 종료일을
    ``censor_date`` 로 고정한다. 사건일의 최댓값으로 검열일을 대체하지 않는다.
    """
    if censor_date is None:
        raise MissingCensorDateError(
            "censor_date 없이 변환할 수 없습니다. "
            "credit-survival 0.2.0 은 이 값을 사건일 최댓값으로 당깁니다."
        )
    censor = _ensure_date(censor_date, field="censor_date")
    for column in (id_col, start_col):
        if column not in df.columns:
            raise SurvivalPanelError(f"'{column}' 열이 없습니다.")

    work = df.copy()
    work["_start"] = _to_date_series(work[start_col])
    if event_date_col and event_date_col in work.columns:
        work["_event_date"] = _to_date_series(work[event_date_col])
    else:
        work["_event_date"] = pd.NaT

    rows: list[dict[str, object]] = []
    skipped_missing_start = 0
    skipped_negative = 0
    for firm_id, group in work.groupby(id_col, sort=True):
        start = group["_start"].min()
        if pd.isna(start):
            skipped_missing_start += 1
            continue
        event_dates = group["_event_date"].dropna()
        event_date = event_dates.min() if len(event_dates) else None
        if event_date is not None and event_date <= censor:
            end, event = event_date, 1
        else:
            end, event = censor, 0
        duration = (end - start).days
        if duration < 0:
            skipped_negative += 1
            continue
        rows.append(
            {
                id_col: firm_id,
                "start": start,
                "end": end,
                "duration": float(duration),
                "event": event,
            }
        )
    out = pd.DataFrame(rows)
    out.attrs["report"] = {
        "n_firms_input": int(work[id_col].nunique(dropna=True)),
        "n_firms_used": len(out),
        "skipped_missing_start": skipped_missing_start,
        "skipped_negative_duration": skipped_negative,
        "censor_date": censor.isoformat(),
    }
    return out


@dataclass
class PanelReport:
    n_firms_input: int = 0
    n_firms_used: int = 0
    n_rows: int = 0
    n_events: int = 0
    skipped_missing_start: int = 0
    skipped_zero_length: int = 0
    event_at_start: int = 0
    rows_without_covariates: int = 0
    censor_date: str = ""

    def as_dict(self) -> dict[str, object]:
        return {
            "n_firms_input": self.n_firms_input,
            "n_firms_used": self.n_firms_used,
            "n_rows": self.n_rows,
            "n_events": self.n_events,
            "skipped_missing_start": self.skipped_missing_start,
            "skipped_zero_length": self.skipped_zero_length,
            "event_at_start": self.event_at_start,
            "rows_without_covariates": self.rows_without_covariates,
            "censor_date": self.censor_date,
        }


def build_start_stop_panel(
    firms: pd.DataFrame,
    *,
    covariates: pd.DataFrame | None = None,
    id_col: str = "firm_id",
    start_col: str = "obs_start",
    end_col: str | None = "obs_end",
    event_date_col: str | None = "closure_date",
    censor_date: dt.date | str | None = None,
    covariate_year_col: str = "obs_year",
    covariate_lag: int = 0,
    report: PanelReport | None = None,
) -> pd.DataFrame:
    """기업 단위 자료를 연 단위 (t0, t1] start-stop 패널로 확장한다.

    Args:
        firms: 기업 단위 자료. id, start, (end), (event_date) 열.
        covariates: (id, year) 단위 시간가변 공변량. 없으면 생략.
        censor_date: 우측검열 기준일(필수).
        covariate_year_col: covariates 의 연도 열 이름.
        covariate_lag: 공변량 시차(0=동일 연도, 1=전년도 값 사용).
        report: 전달하면 집계를 채워 넣는다.

    Returns:
        columns: [id, t0, t1, duration_days, event, interval_year, cluster_var, *covariates]
    """
    if censor_date is None:
        raise MissingCensorDateError(
            "censor_date 없이 패널을 만들 수 없습니다. "
            "자료 종료일(예: 2022-06-30)을 명시하세요."
        )
    censor = _ensure_date(censor_date, field="censor_date")
    if id_col not in firms.columns or start_col not in firms.columns:
        raise SurvivalPanelError(f"'{id_col}', '{start_col}' 열이 기업 자료에 필요합니다.")

    rep = report if report is not None else PanelReport()
    rep.censor_date = censor.isoformat()

    work = firms.copy()
    work["_start"] = _to_date_series(work[start_col])
    work["_end"] = (
        _to_date_series(work[end_col]) if end_col and end_col in work.columns else pd.NaT
    )
    work["_event_date"] = (
        _to_date_series(work[event_date_col])
        if event_date_col and event_date_col in work.columns
        else pd.NaT
    )
    rep.n_firms_input = int(work[id_col].nunique(dropna=True))

    rows: list[dict[str, object]] = []
    used_firms: set[object] = set()
    for firm_id, group in work.groupby(id_col, sort=True):
        start = group["_start"].min()
        if pd.isna(start):
            rep.skipped_missing_start += 1
            continue
        end_candidates = [censor]
        group_end = group["_end"].dropna()
        if len(group_end):
            end_candidates.append(group_end.min())
        end = min(end_candidates)
        event_dates = group["_event_date"].dropna()
        event_date = event_dates.min() if len(event_dates) else None
        is_event = event_date is not None and event_date <= censor
        if is_event:
            end = min(end, event_date)
        if end == start:
            rep.event_at_start += 1 if is_event else 0
            rep.skipped_zero_length += 1
            continue
        if end < start:
            rep.skipped_zero_length += 1
            continue
        used_firms.add(firm_id)
        cursor = start
        while cursor < end:
            next_year_start = dt.date(cursor.year + 1, 1, 1)
            segment_end = min(end, next_year_start)
            event_flag = int(is_event and segment_end == end and event_date == segment_end)
            rows.append(
                {
                    id_col: firm_id,
                    "t0": cursor,
                    "t1": segment_end,
                    "duration_days": (segment_end - cursor).days,
                    "event": event_flag,
                    "interval_year": cursor.year,
                    "cluster_var": firm_id,
                }
            )
            cursor = segment_end

    panel = pd.DataFrame(rows)
    if panel.empty:
        raise SurvivalPanelError("start-stop 패널이 0행입니다. 날짜·검열일을 확인하세요.")

    if covariates is not None:
        if id_col not in covariates.columns or covariate_year_col not in covariates.columns:
            raise SurvivalPanelError(
                f"공변량에는 '{id_col}' 와 '{covariate_year_col}' 열이 필요합니다."
            )
        cov = covariates.copy()
        cov["_cov_year"] = pd.to_numeric(cov[covariate_year_col], errors="coerce") - int(
            covariate_lag
        )
        cov = cov.drop(columns=[covariate_year_col])
        panel = panel.merge(
            cov,
            left_on=[id_col, "interval_year"],
            right_on=[id_col, "_cov_year"],
            how="left",
        )
        panel = panel.drop(columns=["_cov_year"])
        cov_cols = [c for c in cov.columns if c not in (id_col,)]
        if cov_cols:
            rep.rows_without_covariates = int(panel[cov_cols[0]].isna().sum())

    rep.n_firms_used = len(used_firms)
    rep.n_rows = len(panel)
    rep.n_events = int(panel["event"].sum())
    panel = panel.sort_values([id_col, "t0"]).reset_index(drop=True)
    return panel


def validate_start_stop(
    panel: pd.DataFrame,
    *,
    censor_date: dt.date | str | None = None,
    id_col: str = "firm_id",
) -> dict[str, int]:
    """start-stop 패널의 구조를 검사한다. 위반은 예외, 경고성 항목은 집계로 반환."""
    required = {id_col, "t0", "t1", "duration_days", "event"}
    missing = required - set(panel.columns)
    if missing:
        raise SurvivalPanelError(f"패널에 필요한 열이 없습니다: {sorted(missing)}")
    if panel.empty:
        raise SurvivalPanelError("패널이 비어 있습니다.")

    t0 = pd.to_datetime(panel["t0"])
    t1 = pd.to_datetime(panel["t1"])
    if (t0 >= t1).any():
        bad = int((t0 >= t1).sum())
        raise SurvivalPanelError(f"t0 >= t1 인 구간 {bad}건")
    if (panel["duration_days"] != (t1 - t0).dt.days).any():
        raise SurvivalPanelError("duration_days 가 (t1 - t0) 와 일치하지 않습니다.")

    event_values = set(panel["event"].unique().tolist())
    if not event_values.issubset({0, 1}):
        raise SurvivalPanelError(f"event 값이 0/1 이 아닙니다: {sorted(event_values)}")

    if censor_date is not None:
        censor = pd.Timestamp(_ensure_date(censor_date, field="censor_date"))
        over = int((t1 > censor).sum())
        if over:
            raise SurvivalPanelError(f"검열일 이후로 끝나는 구간 {over}건")

    events_per_firm = panel.groupby(id_col)["event"].sum()
    if (events_per_firm > 1).any():
        bad = events_per_firm[events_per_firm > 1].index.tolist()[:5]
        raise SurvivalPanelError(f"기업당 사건이 2건 이상인 예: {bad}")

    overlaps = 0
    gaps = 0
    for _, group in panel.groupby(id_col, sort=False):
        group = group.sort_values("t0")
        prev_t1 = None
        for row in group.itertuples(index=False):
            row_t0, row_t1 = pd.Timestamp(row.t0), pd.Timestamp(row.t1)
            if prev_t1 is not None:
                if row_t0 < prev_t1:
                    overlaps += 1
                elif row_t0 > prev_t1:
                    gaps += 1
            prev_t1 = row_t1
    if overlaps:
        raise SurvivalPanelError(f"구간이 겹치는 기업–구간 {overlaps}건")
    return {
        "n_rows": int(len(panel)),
        "n_firms": int(panel[id_col].nunique()),
        "n_events": int(panel["event"].sum()),
        "gaps": gaps,
        "overlaps": overlaps,
    }


def collapse_to_firm_level(panel: pd.DataFrame, *, id_col: str = "firm_id") -> pd.DataFrame:
    """start-stop 패널을 기업 단위 duration/event 로 접는다(기술통계·KM 용)."""
    rows = []
    for firm_id, group in panel.groupby(id_col, sort=True):
        rows.append(
            {
                id_col: firm_id,
                "start": group["t0"].min(),
                "end": group["t1"].max(),
                "duration": float(group["duration_days"].sum()),
                "event": int(group["event"].max()),
                "n_intervals": int(len(group)),
            }
        )
    return pd.DataFrame(rows)
