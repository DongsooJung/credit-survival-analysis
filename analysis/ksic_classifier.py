"""반도체 가치사슬 KSIC 분류기.

credit-survival 0.2.0 의 ``load_credit_panel(industries=[...])`` 은 DataFrame 에
``industry_ksic`` 열이 없으면 필터를 조용히 건너뛰어 전 표본을 통과시킨다
(감사에서 확인된 함정 1). 이 모듈은 그와 반대로,

* 업종 코드 열이 없으면 **예외**를 내고,
* 분류되지 않은 코드를 0/1 로 조용히 바꾸지 않고 ``UNCLASSIFIED`` 로 남겨 세고,
* 자릿수가 너무 거친 코드(2자리 등)를 자동 포함하지 않으며,
* KSIC 개정판이 없을 때 코드 재사용 구간(예: 26292)은 **추측하지 않고 예외**를 낸다.

규칙표는 ``rules/semiconductor_value_chain_ksic_rules.csv`` 이며, 각 행은
코드 1개(또는 prefix 1개)에 대한 판정·근거·경계 상태를 담는다.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal

import pandas as pd

Role = Literal["include", "exclude", "boundary", "candidate", "context", "note"]
MatchType = Literal["exact", "prefix"]


# --------------------------------------------------------------------------- errors
class KsicClassifierError(ValueError):
    """분류기 오류의 공통 부모."""


class MissingIndustryColumnError(KsicClassifierError):
    """업종 코드 열이 없을 때. (패키지의 '조용한 무통과' 함정 방지)"""


class EmptyIndustryColumnError(KsicClassifierError):
    """업종 코드 열은 있으나 값이 전부 비어 있을 때."""


class AmbiguousKsicVersionError(KsicClassifierError):
    """KSIC 개정판을 정할 수 없는데 코드 의미가 개정판별로 다른 경우."""


class InvalidKsicCodeError(KsicClassifierError):
    """strict 모드에서 형식 오류 코드를 만났을 때."""


class EmptySampleError(KsicClassifierError):
    """필터 결과가 0행일 때. 빈 표본을 정상 결과로 넘기지 않는다."""


# --------------------------------------------------------------------------- normalize
SEPARATORS = str.maketrans({c: None for c in " \t\r\n-._,/"})
SECTION_RANGES: tuple[tuple[int, int, str], ...] = (
    (1, 3, "A"),
    (5, 8, "B"),
    (10, 34, "C"),
    (35, 35, "D"),
    (36, 39, "E"),
    (41, 42, "F"),
    (45, 47, "G"),
    (49, 52, "H"),
    (55, 56, "I"),
    (58, 63, "J"),
    (64, 66, "K"),
    (68, 68, "L"),
    (69, 76, "M"),
    (77, 82, "N"),
    (84, 84, "O"),
    (85, 85, "P"),
    (86, 87, "Q"),
    (90, 91, "R"),
    (94, 96, "S"),
    (97, 98, "T"),
    (99, 99, "U"),
)


@dataclass(frozen=True)
class NormalizedCode:
    """정규화 결과. problem 이 None 이면 code/level 이 채워진다."""

    raw: str
    code: str | None
    level: int | None
    problem: str | None  # empty | non_numeric | bad_length | None


def normalize_ksic_code(value: object) -> NormalizedCode:
    """KSIC 코드를 문자열로 정규화한다.

    * 앞자리 0 을 보존한다(정수 변환 금지).
    * 전각 숫자(NFKC)·공백·하이픈·점·쉼표를 정리한다.
    * 'C2611' 처럼 대분류 문자로 시작하면 문자를 떼어낸다.
    * KSIC 자릿수(2~5)를 벗어나면 problem 으로 남긴다(임의 절단 금지).
    """
    if value is None:
        return NormalizedCode(raw="", code=None, level=None, problem="empty")
    if isinstance(value, float) and pd.isna(value):
        return NormalizedCode(raw="", code=None, level=None, problem="empty")
    raw = str(value).strip()
    if raw == "" or raw.lower() in {"nan", "none", "null", "<na>"}:
        return NormalizedCode(raw=raw, code=None, level=None, problem="empty")

    text = unicodedata.normalize("NFKC", raw).translate(SEPARATORS).upper()
    prefix_stripped = text.lstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    if prefix_stripped and prefix_stripped.isdigit():
        text = prefix_stripped
    if text == "":
        return NormalizedCode(raw=raw, code=None, level=None, problem="empty")
    if not text.isdigit():
        return NormalizedCode(raw=raw, code=None, level=None, problem="non_numeric")
    if not 2 <= len(text) <= 5:
        return NormalizedCode(raw=raw, code=None, level=None, problem="bad_length")
    return NormalizedCode(raw=raw, code=text, level=len(text), problem=None)


def ksic_section(code: object) -> str | None:
    """KSIC 숫자 코드의 대분류 문자(A~U). 26·29 → 'C', 46 → 'G'."""
    if not isinstance(code, str) or not code.isdigit() or len(code) < 2:
        return None
    division = int(code[:2])
    for lo, hi, letter in SECTION_RANGES:
        if lo <= division <= hi:
            return letter
    return None


# --------------------------------------------------------------------------- rules
@dataclass(frozen=True)
class Rule:
    rule_id: str
    versions: tuple[str, ...]
    stage_code: str
    stage_label: str
    segment: str
    code: str
    level: int
    code_name: str
    match_type: MatchType
    role: Role
    scope: str
    is_semiconductor: bool
    toggle: str
    boundary_status: str
    priority: int
    rationale: str
    evidence: str
    note: str

    def applies_to_version(self, version: str | None) -> bool:
        if version is None:
            return True
        return version in self.versions


@dataclass(frozen=True)
class MatchResult:
    """한 코드에 대한 판정 결과."""

    code: str | None
    level: int | None
    problem: str | None
    version_used: str | None
    rule_id: str | None
    stage_code: str
    stage_label: str
    segment: str
    is_semiconductor: bool
    scope: str
    boundary_status: str
    boundary_flag: str
    note: str
    action: str  # include | exclude | exclude_candidate | exclude_context | unclassified | invalid
    class_level_placeholder: bool = False


UNCLASSIFIED_STAGE = "UNCLASSIFIED"
UNCLASSIFIED_LABEL = "미분류"


class RuleTable:
    """KSIC 규칙표 로더·매처."""

    REQUIRED_COLUMNS = (
        "rule_id",
        "ksic_version",
        "stage_code",
        "stage_label",
        "segment",
        "code",
        "level",
        "code_name",
        "match_type",
        "role",
        "scope",
        "is_semiconductor",
        "toggle",
        "boundary_status",
        "priority",
        "rationale",
        "evidence",
        "note",
    )
    VALID_ROLES = {"include", "exclude", "boundary", "candidate", "context", "note"}

    def __init__(self, rules: Iterable[Rule], *, source: str = "<memory>") -> None:
        self.rules = tuple(rules)
        self.source = source
        self._code_rules = tuple(r for r in self.rules if r.code and r.role != "note")
        self._codes_by_version: dict[str, frozenset[str]] = {}
        for version in ("9", "10", "11"):
            self._codes_by_version[version] = frozenset(
                r.code for r in self._code_rules if r.applies_to_version(version)
            )
        self.ambiguous_codes = self._find_ambiguous_codes()

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, path: str | Path) -> "RuleTable":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"KSIC 규칙표가 없습니다: {path}")
        df = pd.read_csv(path, dtype=str, encoding="utf-8-sig").fillna("")
        missing = [c for c in cls.REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise KsicClassifierError(f"규칙표에 필요한 열이 없습니다: {missing}")
        rules: list[Rule] = []
        seen_ids: set[str] = set()
        for idx, row in df.iterrows():
            rule = cls._row_to_rule(row, line=idx + 2)
            if rule.rule_id in seen_ids:
                raise KsicClassifierError(f"rule_id 중복: {rule.rule_id} (행 {idx + 2})")
            seen_ids.add(rule.rule_id)
            rules.append(rule)
        if not rules:
            raise KsicClassifierError(f"규칙표가 비어 있습니다: {path}")
        return cls(rules, source=str(path))

    @classmethod
    def _row_to_rule(cls, row: pd.Series, *, line: int) -> Rule:
        role = str(row["role"]).strip()
        if role not in cls.VALID_ROLES:
            raise KsicClassifierError(f"행 {line}: 알 수 없는 role '{role}'")
        match_type = str(row["match_type"]).strip() or "exact"
        if match_type not in ("exact", "prefix"):
            raise KsicClassifierError(f"행 {line}: match_type '{match_type}'")
        raw_versions = str(row["ksic_version"]).strip()
        if raw_versions.lower() == "all":
            versions = ("9", "10", "11")
        else:
            versions = tuple(
                v.strip() for v in raw_versions.replace(";", ",").split(",") if v.strip()
            )
        if not versions or any(v not in ("9", "10", "11") for v in versions):
            raise KsicClassifierError(f"행 {line}: ksic_version 값이 잘못되었습니다.")
        raw_code = str(row["code"]).strip()
        code = ""
        level = 0
        if raw_code:
            norm = normalize_ksic_code(raw_code)
            if norm.problem is not None:
                raise KsicClassifierError(f"행 {line}: 코드 '{raw_code}' 형식 오류({norm.problem})")
            code = norm.code or ""
            level = norm.level or 0
            try:
                declared = int(float(str(row["level"]).strip()))
            except ValueError as exc:
                raise KsicClassifierError(f"행 {line}: level 이 숫자가 아닙니다.") from exc
            if declared != level:
                raise KsicClassifierError(
                    f"행 {line}: level={declared} 이 코드 자릿수 {level} 과 다릅니다."
                )
        return Rule(
            rule_id=str(row["rule_id"]).strip(),
            versions=versions,
            stage_code=str(row["stage_code"]).strip(),
            stage_label=str(row["stage_label"]).strip(),
            segment=str(row["segment"]).strip(),
            code=code,
            level=level,
            code_name=str(row["code_name"]).strip(),
            match_type=match_type,  # type: ignore[arg-type]
            role=role,  # type: ignore[arg-type]
            scope=str(row["scope"]).strip(),
            is_semiconductor=str(row["is_semiconductor"]).strip() == "1",
            toggle=str(row["toggle"]).strip(),
            boundary_status=str(row["boundary_status"]).strip(),
            priority=int(float(str(row["priority"]).strip() or 0)),
            rationale=str(row["rationale"]).strip(),
            evidence=str(row["evidence"]).strip(),
            note=str(row["note"]).strip(),
        )

    def _find_ambiguous_codes(self) -> frozenset[str]:
        """개정판에 따라 의미가 달라지는 코드.

        같은 숫자 코드가 10차와 11차에서 서로 다른 항목명을 가지면,
        개정판 없이 코드만으로 판정해서는 안 된다.
        """
        names: dict[str, set[str]] = {}
        for rule in self._code_rules:
            names.setdefault(rule.code, set()).add(rule.code_name)
        return frozenset(code for code, seen in names.items() if len(seen) > 1)

    def rule_by_id(self, rule_id: str) -> Rule:
        for rule in self.rules:
            if rule.rule_id == rule_id:
                return rule
        raise KeyError(rule_id)

    # ------------------------------------------------------------------ matching
    def match(
        self,
        code: str | None,
        *,
        version: str | None = None,
        include_led: bool = False,
        include_candidates: bool = False,
    ) -> MatchResult:
        """정규화된 코드 1개를 판정한다.

        우선순위: 코드가 긴(구체적인) 규칙 → priority. 따라서 2927(include)과
        29272(exclude)가 함께 걸리면 29272 가 이긴다.
        """
        if code is None:
            return self._unclassified(None, None, "empty", version)
        level = len(code)
        if version is not None and code in self.ambiguous_codes and version not in (
            "9",
            "10",
            "11",
        ):
            raise AmbiguousKsicVersionError(code)
        matches = [
            rule
            for rule in self._code_rules
            if rule.applies_to_version(version) and code.startswith(rule.code)
        ]
        if not matches:
            return self._unclassified(code, level, "unmatched", version)
        matches.sort(key=lambda r: (len(r.code), r.priority, r.rule_id), reverse=True)
        rule = matches[0]
        class_level = False
        if len(rule.code) != level and len(rule.code) in (4, 3, 2):
            # 5자리 코드가 4자리 규칙에만 걸린 경우: 세분류 수준 표기일 수 있다.
            class_level = level == len(rule.code) + 1 and code.endswith("0")

        action = "include"
        flag = ""
        note = rule.note
        boundary_status = rule.boundary_status
        is_semi = rule.is_semiconductor
        stage_code = rule.stage_code
        stage_label = rule.stage_label
        segment = rule.segment
        scope = rule.scope

        if rule.role == "include":
            action = "include"
        elif rule.role == "exclude":
            action = "exclude"
            flag = "EXCLUDED"
        elif rule.role == "context":
            action = "exclude_context"
            flag = "CONTEXT"
        elif rule.role == "boundary":
            if rule.toggle == "include_led" and include_led:
                action = "include"
                is_semi = True
                flag = "LED_INCLUDED"
            else:
                action = "exclude"
                is_semi = False
                flag = "LED" if rule.toggle == "include_led" else "BOUNDARY"
        elif rule.role == "candidate":
            if include_candidates:
                action = "include"
                is_semi = True
                flag = "CANDIDATE_INCLUDED"
            else:
                action = "exclude_candidate"
                is_semi = False
                flag = "CANDIDATE"
        elif rule.role == "note":  # 방어적: note 는 _code_rules 에서 제외됨
            return self._unclassified(code, level, "unmatched", version)

        if action == "include" and level < 3 and rule.role != "include":
            action = "unclassified"
            is_semi = False
        return MatchResult(
            code=code,
            level=level,
            problem=None,
            version_used=version,
            rule_id=rule.rule_id,
            stage_code=stage_code,
            stage_label=stage_label,
            segment=segment,
            is_semiconductor=is_semi,
            scope=scope,
            boundary_status=boundary_status,
            boundary_flag=flag,
            note=note,
            action=action,
            class_level_placeholder=class_level,
        )

    def _unclassified(
        self, code: str | None, level: int | None, problem: str, version: str | None
    ) -> MatchResult:
        return MatchResult(
            code=code,
            level=level,
            problem=problem,
            version_used=version,
            rule_id=None,
            stage_code=UNCLASSIFIED_STAGE,
            stage_label=UNCLASSIFIED_LABEL,
            segment="",
            is_semiconductor=False,
            scope="unclassified",
            boundary_status="확인 필요",
            boundary_flag="UNCLASSIFIED",
            note="규칙표에 없는 코드 — 임의로 0/1 처리하지 말고 원자료 코드표를 확인",
            action="unclassified" if problem == "unmatched" else "invalid",
        )


# --------------------------------------------------------------------------- classify
def _resolve_version(
    version: object,
    *,
    default_version: str | None,
    code: str | None,
    table: RuleTable,
) -> str | None:
    if version is not None and str(version).strip() != "":
        text = str(version).strip()
        if text.endswith(".0"):
            text = text[:-2]
        if text not in ("9", "10", "11"):
            raise AmbiguousKsicVersionError(f"KSIC 개정판 '{text}' 을 해석할 수 없습니다.")
        return text
    if default_version is not None:
        return default_version
    if code is not None and code in table.ambiguous_codes:
        raise AmbiguousKsicVersionError(
            f"코드 {code} 는 개정판(10차/11차)에 따라 의미가 다릅니다. "
            "ksic_version 열 또는 default_version 을 지정하세요."
        )
    return None


def classify_frame(
    df: pd.DataFrame,
    table: RuleTable,
    *,
    code_col: str = "ksic_code",
    version_col: str | None = "ksic_version",
    default_version: str | None = "10",
    include_led: bool = False,
    include_candidates: bool = False,
    min_code_level: int = 3,
    on_invalid: Literal["label", "error"] = "label",
) -> pd.DataFrame:
    """DataFrame 에 가치사슬 판정 열을 붙여 반환한다(원본 불변).

    Args:
        df: 기업–연도(또는 기업) 단위 자료.
        table: RuleTable.
        code_col: KSIC 코드 열 이름. 없으면 MissingIndustryColumnError.
        version_col: 개정판 열 이름. 없으면 default_version 사용.
        default_version: 개정판 열이 없을 때 적용할 KSIC 개정판.
        include_led: LED(26121) 포함 여부.
        include_candidates: 경계 후보 코드 포함 여부.
        min_code_level: 이보다 거친 코드는 포함하지 않고 unclassified 로 남긴다.
        on_invalid: 형식 오류 코드를 라벨로 남길지(label) 예외를 낼지(error).

    Returns:
        원본 열 + 다음 열:
            ksic_code_norm, ksic_level, ksic_problem, ksic_version_used,
            vc_rule_id, value_chain_stage, value_chain_segment,
            is_semiconductor, vc_scope, vc_boundary_status, vc_boundary_flag,
            vc_class_level, vc_note, industry_ksic, peer_group
    """
    if code_col not in df.columns:
        raise MissingIndustryColumnError(
            f"'{code_col}' 열이 없습니다. 업종 필터를 조용히 건너뛰지 않습니다. "
            "KED 원자료의 업종 열 이름을 먼저 확인하세요(체크리스트 C11)."
        )
    if df.empty:
        raise EmptyIndustryColumnError("입력 DataFrame 이 비어 있습니다.")
    series = df[code_col]
    non_null = series.notna() & (series.astype("string").str.strip() != "")
    if not bool(non_null.any()):
        raise EmptyIndustryColumnError(
            f"'{code_col}' 열의 값이 모두 비어 있습니다. 코드표 위치를 확인하세요."
        )

    normalized: dict[object, NormalizedCode] = {}
    for value in series.dropna().unique().tolist():
        normalized[value] = normalize_ksic_code(value)

    code_map = {k: v.code for k, v in normalized.items()}
    # 유효 코드는 '' 로 둔다. None 을 쓰면 pandas map 이 NaN 으로 바꾸어 '형식오류'로 오인된다.
    problem_map = {k: (v.problem or "") for k, v in normalized.items()}

    out = df.copy()
    out["ksic_code_norm"] = series.map(code_map)
    problems = series.map(problem_map).astype(object)
    problems[series.isna()] = "empty"
    out["ksic_problem"] = problems

    invalid_mask = out["ksic_problem"].isin(["non_numeric", "bad_length"])
    if on_invalid == "error" and bool(invalid_mask.any()):
        bad = out.loc[invalid_mask, code_col].astype(str).head(5).tolist()
        raise InvalidKsicCodeError(f"형식 오류 코드 {int(invalid_mask.sum())}건. 예: {bad}")

    # 개정판 해석: 코드별로 한 번만.
    version_series: list[str | None] = []
    if version_col and version_col in out.columns:
        raw_versions = out[version_col].tolist()
    else:
        raw_versions = [None] * len(out)
    for raw_version, code in zip(raw_versions, out["ksic_code_norm"].tolist()):
        version_series.append(
            _resolve_version(
                raw_version, default_version=default_version, code=code, table=table
            )
        )
    out["ksic_version_used"] = version_series

    rows: list[dict[str, object]] = []
    for code, version, problem in zip(
        out["ksic_code_norm"].tolist(),
        out["ksic_version_used"].tolist(),
        out["ksic_problem"].tolist(),
    ):
        if code is None or (problem not in (None, "")):
            result = table._unclassified(code, None, problem or "empty", version)
        else:
            result = table.match(
                code,
                version=version,
                include_led=include_led,
                include_candidates=include_candidates,
            )
        if result.action == "include" and result.level is not None and (
            result.level < min_code_level
        ):
            result = MatchResult(
                **{
                    **result.__dict__,
                    "action": "unclassified",
                    "is_semiconductor": False,
                    "stage_code": UNCLASSIFIED_STAGE,
                    "stage_label": UNCLASSIFIED_LABEL,
                    "boundary_flag": "TOO_COARSE",
                    "note": f"{result.level}자리 코드는 min_code_level={min_code_level} "
                    "보다 거칠어 자동 포함하지 않음",
                }
            )
        if result.action == "unclassified" and result.level is not None and (
            result.level < min_code_level
        ):
            result = MatchResult(
                **{
                    **result.__dict__,
                    "boundary_flag": "TOO_COARSE",
                    "note": f"{result.level}자리 코드는 너무 거칠어 표본을 특정할 수 없음"
                    f"(min_code_level={min_code_level})",
                }
            )
        rows.append(
            {
                "ksic_code_norm": result.code,
                "ksic_level": result.level,
                "ksic_problem": result.problem,
                "ksic_version_used": result.version_used,
                "vc_rule_id": result.rule_id,
                "value_chain_stage": result.stage_code,
                "value_chain_segment": result.segment,
                "is_semiconductor": int(result.is_semiconductor),
                "vc_scope": result.scope,
                "vc_boundary_status": result.boundary_status,
                "vc_boundary_flag": result.boundary_flag,
                "vc_class_level": int(result.class_level_placeholder),
                "vc_note": result.note,
                "vc_action": result.action,
            }
        )
    detail = pd.DataFrame(rows, index=out.index)
    for column in detail.columns:
        out[column] = detail[column]

    out["is_semiconductor"] = out["is_semiconductor"].astype(int)
    out["industry_ksic"] = out["ksic_code_norm"].map(ksic_section)
    out["peer_group"] = [
        "semiconductor_core"
        if semi == 1
        else (
            "same_2digit_non_semi"
            if isinstance(code, str) and code.startswith("26")
            else ("manufacturing_non_semi" if section == "C" else "outside")
        )
        for semi, code, section in zip(
            out["is_semiconductor"].tolist(),
            out["ksic_code_norm"].tolist(),
            out["industry_ksic"].tolist(),
        )
    ]
    return out


def filter_semiconductor(df: pd.DataFrame, *, allow_empty: bool = False) -> pd.DataFrame:
    """반도체 코어 표본만 남긴다. 0행이면 예외(조용한 무통과 방지)."""
    if "is_semiconductor" not in df.columns:
        raise KsicClassifierError("classify_frame() 을 먼저 실행하세요.")
    out = df[df["is_semiconductor"] == 1].reset_index(drop=True)
    if out.empty and not allow_empty:
        raise EmptySampleError(
            "반도체 코어 표본이 0행입니다. 규칙표·코드 자릿수·개정판을 확인하기 전에는 "
            "이 결과를 표본으로 쓰지 마세요."
        )
    return out


def summarize_classification(df: pd.DataFrame) -> dict[str, object]:
    """분류 결과 요약(표본 흐름표·로그용)."""
    if "vc_action" not in df.columns:
        raise KsicClassifierError("classify_frame() 을 먼저 실행하세요.")
    n = len(df)
    actions = df["vc_action"].value_counts().to_dict()
    flags = df.loc[df["vc_boundary_flag"] != "", "vc_boundary_flag"].value_counts().to_dict()
    stages = df.loc[df["is_semiconductor"] == 1, "value_chain_stage"].value_counts().to_dict()
    unclassified = int(
        df["vc_action"].isin(["unclassified", "invalid"]).sum()
    )
    return {
        "n_rows": n,
        "n_semiconductor": int((df["is_semiconductor"] == 1).sum()),
        "n_unclassified": unclassified,
        "unclassified_rate": round(unclassified / n, 4) if n else 0.0,
        "actions": actions,
        "boundary_flags": flags,
        "stage_counts": stages,
    }
