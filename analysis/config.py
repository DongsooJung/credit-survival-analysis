"""파이프라인 설정.

설계 원칙
---------
1. ``censor_date`` 는 반드시 명시한다. 기본값을 두지 않는다.
   credit-survival 0.2.0 의 ``to_survival_format(censor_date=None)`` 은 검열일을
   '관측된 사건일의 최댓값'으로 당겨 쓰기 때문에, 명시하지 않으면 우측검열이
   짧아진다(감사에서 확인된 함정 2). 이 모듈은 그 실수를 구조적으로 막는다.
2. KSIC 규칙표 경로·기본 개정판·경계 규칙 스위치를 한 곳에 고정한다.
   분석 스크립트마다 다른 규칙표를 쓰는 일을 막기 위해서다.
"""

from __future__ import annotations

import datetime as dt
import os
from dataclasses import dataclass, replace
from pathlib import Path

RULE_FILENAME = "semiconductor_value_chain_ksic_rules.csv"
DEFAULT_RULE_PATH = Path(__file__).resolve().parent / "rules" / RULE_FILENAME
VALID_KSIC_VERSIONS = ("9", "10", "11")


class ConfigError(ValueError):
    """설정 오류의 공통 부모."""


class MissingCensorDateError(ConfigError):
    """검열일이 지정되지 않았을 때.

    credit-survival 0.2.0 함정(검열일 자동 축소)을 막기 위해 의도적으로 발생시킨다.
    """


def parse_date(value: object, *, field_name: str = "date") -> dt.date:
    """날짜 입력을 datetime.date 로 정규화한다.

    None 은 통과시키지 않는다(호출부에서 검열일 여부를 먼저 판단한다).
    """
    if value is None or value == "":
        raise ConfigError(f"{field_name} 값이 비어 있습니다.")
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    if isinstance(value, str):
        text = value.strip().replace(".", "-").replace("/", "-")
        parts = text.split("-")
        try:
            if len(parts) == 3 and all(p.isdigit() for p in parts):
                return dt.date(int(parts[0]), int(parts[1]), int(parts[2]))
            return dt.date.fromisoformat(text)
        except ValueError as exc:
            raise ConfigError(
                f"{field_name}='{value}' 를 YYYY-MM-DD 형식으로 읽을 수 없습니다."
            ) from exc
    raise ConfigError(f"{field_name} 형식이 지원되지 않습니다: {type(value)!r}")


@dataclass(frozen=True)
class PipelineConfig:
    """파이프라인 1회 실행 설정.

    Attributes:
        censor_date: 우측검열 기준일(필수). 예: KED 제공 종료일 2022-06-30.
        rule_path: KSIC 규칙표 CSV 경로.
        output_dir: 산출물 디렉터리.
        default_ksic_version: 자료에 개정판 열이 없을 때 적용할 KSIC 개정판.
            KED 2021~2022년 관측치는 10차(2017.7.1~2023.12.31)가 적용 대상이다.
        include_led: LED(26121) 를 반도체 표본에 포함할지. 기본 제외.
        include_candidates: 경계 후보 코드(소재·검사장비·기판 등)를 포함할지.
            기본 False. True 로 두면 후보 규칙이 '잠정 포함'으로 작동한다.
        strict_unknown: 미분류·형식오류 코드가 있으면 예외를 낼지.
        min_code_level: 이보다 거친 자릿수(2자리 등)는 자동 포함하지 않는다.
    """

    censor_date: dt.date
    rule_path: Path = DEFAULT_RULE_PATH
    output_dir: Path = Path("outputs")
    default_ksic_version: str = "10"
    include_led: bool = False
    include_candidates: bool = False
    strict_unknown: bool = False
    min_code_level: int = 3

    def __post_init__(self) -> None:
        if self.censor_date is None:
            raise MissingCensorDateError(
                "censor_date 를 반드시 지정해야 합니다. "
                "생략하면 credit-survival 0.2.0 이 검열일을 사건일 최댓값으로 당깁니다."
            )
        object.__setattr__(self, "censor_date", parse_date(self.censor_date, field_name="censor_date"))
        object.__setattr__(self, "rule_path", Path(self.rule_path))
        object.__setattr__(self, "output_dir", Path(self.output_dir))

        version = str(self.default_ksic_version).strip()
        if version not in VALID_KSIC_VERSIONS:
            raise ConfigError(
                f"default_ksic_version='{self.default_ksic_version}' 는 지원하지 않습니다. "
                f"가능한 값: {', '.join(VALID_KSIC_VERSIONS)}"
            )
        object.__setattr__(self, "default_ksic_version", version)

        if int(self.min_code_level) not in (2, 3, 4, 5):
            raise ConfigError("min_code_level 은 2~5 중 하나여야 합니다.")

    # ------------------------------------------------------------------ helpers
    def with_overrides(self, **changes: object) -> "PipelineConfig":
        """일부 값만 바꾼 새 설정을 만든다(원본 불변)."""
        return replace(self, **changes)

    def ensure_output_dir(self) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        return self.output_dir

    def check_rule_file(self) -> Path:
        if not self.rule_path.exists():
            raise ConfigError(f"KSIC 규칙표를 찾을 수 없습니다: {self.rule_path}")
        return self.rule_path

    def describe(self) -> dict[str, object]:
        """실행 로그에 남길 설정 요약."""
        return {
            "censor_date": self.censor_date.isoformat(),
            "rule_path": str(self.rule_path),
            "output_dir": str(self.output_dir),
            "default_ksic_version": self.default_ksic_version,
            "include_led": self.include_led,
            "include_candidates": self.include_candidates,
            "strict_unknown": self.strict_unknown,
            "min_code_level": self.min_code_level,
        }

    @classmethod
    def from_mapping(cls, mapping: dict[str, object]) -> "PipelineConfig":
        """dict/CLI 인자에서 설정을 만든다. 알 수 없는 키는 오류로 알린다."""
        allowed = {
            "censor_date",
            "rule_path",
            "output_dir",
            "default_ksic_version",
            "include_led",
            "include_candidates",
            "strict_unknown",
            "min_code_level",
        }
        unknown = set(mapping) - allowed
        if unknown:
            raise ConfigError(f"알 수 없는 설정 키: {', '.join(sorted(unknown))}")
        if "censor_date" not in mapping:
            raise MissingCensorDateError("censor_date 가 설정에 없습니다.")
        return cls(**mapping)  # type: ignore[arg-type]

    @classmethod
    def from_env(cls, environ: dict[str, str] | None = None) -> "PipelineConfig":
        """환경변수 기반 설정(재현 실행용).

        KED_CENSOR_DATE, KED_RULE_PATH, KED_OUTPUT_DIR, KED_KSIC_VERSION,
        KED_INCLUDE_LED(0/1), KED_INCLUDE_CANDIDATES(0/1)
        """
        env = dict(os.environ if environ is None else environ)
        if not env.get("KED_CENSOR_DATE"):
            raise MissingCensorDateError("환경변수 KED_CENSOR_DATE 가 필요합니다.")
        return cls(
            censor_date=parse_date(env["KED_CENSOR_DATE"], field_name="KED_CENSOR_DATE"),
            rule_path=Path(env.get("KED_RULE_PATH", DEFAULT_RULE_PATH)),
            output_dir=Path(env.get("KED_OUTPUT_DIR", "outputs")),
            default_ksic_version=env.get("KED_KSIC_VERSION", "10"),
            include_led=env.get("KED_INCLUDE_LED", "0") == "1",
            include_candidates=env.get("KED_INCLUDE_CANDIDATES", "0") == "1",
        )
