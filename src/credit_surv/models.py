"""
생존분석 모형 통합 인터페이스.

모든 모형은 numpy·scipy만으로 직접 구현한다 (lifelines·scikit-survival 불필요).

    - KaplanMeier : 비모수 생존함수
    - CoxModel    : Breslow 부분우도 + 해석적 헤시안, Breslow 기저위험,
                    Schoenfeld 잔차 기반 비례위험 검정
    - AFTModel    : Weibull / Log-normal / Log-logistic 가속실패시간 모형 (MLE)
    - RSFModel    : 로그순위 분할 랜덤 생존 숲 (Ishwaran et al. 2008),
                    OOB C-index, 순열 변수중요도

평가지표:
    - concordance_index      : Harrell's C-index
    - brier_score            : IPCW Brier score (Graf et al. 1999)
    - integrated_brier_score : 시간 구간 적분 Brier score
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Literal, Optional

import numpy as np
import pandas as pd
from scipy import optimize, stats

logger = logging.getLogger(__name__)

_trapz = getattr(np, "trapezoid", None) or np.trapz  # numpy<2 호환

ModelType = Literal["KM", "Cox", "AFT", "RSF", "DeepSurv"]
Distribution = Literal["weibull", "lognormal", "loglogistic"]


# ======================================================================
# 평가지표
# ======================================================================
def concordance_index(
    durations: np.ndarray,
    events: np.ndarray,
    risk_scores: np.ndarray,
    chunk_size: int = 2048,
) -> float:
    """Harrell's C-index.

    위험점수가 높을수록 사건이 먼저 일어나면 일치(concordant)로 본다.

    비교 가능 쌍 (i, j) 정의:
        - i 가 사건(event=1)이고 T_j > T_i, 또는
        - i 가 사건이고 T_j == T_i 이면서 j 가 검열 (사건이 먼저 일어난 것으로 본다)
    두 사건이 같은 시간에 일어난 쌍은 순서를 알 수 없으므로 제외한다.
    위험점수가 같으면 0.5 로 센다.

    Args:
        durations: 관측기간
        events: 1=사건, 0=검열
        risk_scores: 위험 점수 (높을수록 고위험)
        chunk_size: 메모리 제한용 행 블록 크기

    Returns:
        0~1 (0.5=무작위). 비교 가능 쌍이 없으면 0.5.
    """
    d = np.asarray(durations, dtype=float)
    e = np.asarray(events, dtype=int)
    r = np.asarray(risk_scores, dtype=float)
    if not (len(d) == len(e) == len(r)):
        raise ValueError("durations, events, risk_scores 의 길이가 다릅니다.")

    idx = np.flatnonzero(e == 1)
    concordant = 0.0
    permissible = 0.0
    for start in range(0, len(idx), chunk_size):
        rows = idx[start:start + chunk_size]
        di = d[rows][:, None]
        ri = r[rows][:, None]
        comparable = (d[None, :] > di) | ((d[None, :] == di) & (e[None, :] == 0))
        permissible += comparable.sum()
        concordant += ((ri > r[None, :]) & comparable).sum()
        concordant += 0.5 * ((ri == r[None, :]) & comparable).sum()

    if permissible == 0:
        return 0.5
    return float(concordant / permissible)


def _km_censoring_survival(durations: np.ndarray, events: np.ndarray):
    """검열분포 G(t) = P(C > t) 의 KM 추정 (IPCW 가중치용). 계단함수 반환."""
    km = KaplanMeier().fit(durations, 1 - np.asarray(events, dtype=int))
    times, surv = km.timeline_, km.survival_

    def G(t, left: bool = False):
        """G(t), left=True 면 좌극한 G(t−) (t 시점의 검열 감소 직전 값)."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        side = "left" if left else "right"
        pos = np.searchsorted(times, t, side=side) - 1
        out = np.where(pos >= 0, surv[np.clip(pos, 0, None)], 1.0)
        return out

    return G


def brier_score(
    durations: np.ndarray,
    events: np.ndarray,
    survival_at_t: np.ndarray,
    t: float,
    train_durations: Optional[np.ndarray] = None,
    train_events: Optional[np.ndarray] = None,
) -> float:
    """IPCW Brier score at time t (Graf et al. 1999).

    BS(t) = 1/n Σ [ Ŝ(t|x_i)² · 1(T_i ≤ t, δ_i=1) / G(T_i−)
                   + (1 − Ŝ(t|x_i))² · 1(T_i > t) / G(t) ]

    T_i ≤ t 에서 검열된 관측은 가중치 0 이다.

    Args:
        durations, events: 평가 데이터
        survival_at_t: 각 관측의 예측 생존확률 Ŝ(t|x_i)
        t: 평가 시점
        train_durations, train_events: 검열분포 G 추정용 데이터
            (기본값: 평가 데이터)

    Returns:
        0 이상 값 (작을수록 좋음, 정보 없는 0.5 예측은 약 0.25).
    """
    d = np.asarray(durations, dtype=float)
    e = np.asarray(events, dtype=int)
    s = np.asarray(survival_at_t, dtype=float)
    if train_durations is None:
        train_durations, train_events = d, e
    G = _km_censoring_survival(np.asarray(train_durations), np.asarray(train_events))

    g_t = max(float(G(t)[0]), 1e-12)
    # 사건 관측은 사건 직전까지 검열되지 않았을 확률 G(T_i−) 로 가중한다.
    # (같은 기록시간의 검열이 사건 가중치를 키우지 않도록 좌극한을 쓴다.)
    g_ti = np.maximum(G(d, left=True), 1e-12)
    had_event = (d <= t) & (e == 1)
    still_alive = d > t
    contrib = np.where(had_event, s ** 2 / g_ti, 0.0)
    contrib += np.where(still_alive, (1.0 - s) ** 2 / g_t, 0.0)
    return float(contrib.mean())


def integrated_brier_score(
    durations: np.ndarray,
    events: np.ndarray,
    survival_matrix: np.ndarray,
    times: np.ndarray,
    train_durations: Optional[np.ndarray] = None,
    train_events: Optional[np.ndarray] = None,
) -> float:
    """시점 격자 위 Brier score 를 사다리꼴 적분해 구간 길이로 나눈 값.

    Args:
        survival_matrix: (n_obs, n_times) 예측 생존확률
        times: 오름차순 평가 시점 (2개 이상)
    """
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or len(times) < 2:
        raise ValueError("times 는 2개 이상의 1차원 배열이어야 합니다.")
    if np.any(np.diff(times) <= 0):
        raise ValueError("times 는 엄격히 증가해야 합니다.")
    survival_matrix = np.asarray(survival_matrix, dtype=float)
    scores = np.array([
        brier_score(durations, events, survival_matrix[:, k], t,
                    train_durations, train_events)
        for k, t in enumerate(times)
    ])
    return float(_trapz(scores, times) / (times[-1] - times[0]))


# ======================================================================
# 결과 컨테이너
# ======================================================================
@dataclass
class SurvivalResult:
    """생존모형 추정 결과 표준 컨테이너."""

    model_type: ModelType
    coefficients: Optional[pd.Series] = None      # Cox/AFT
    standard_errors: Optional[pd.Series] = None
    hazard_ratios: Optional[pd.Series] = None     # Cox: exp(coef)
    time_ratios: Optional[pd.Series] = None       # AFT: exp(coef)
    p_values: Optional[pd.Series] = None
    concordance_index: float = 0.0
    log_likelihood: Optional[float] = None
    aic: Optional[float] = None
    bic: Optional[float] = None
    feature_importance: Optional[pd.Series] = None  # RSF
    ancillary: Optional[dict] = None              # AFT scale 등
    n_obs: int = 0
    n_events: int = 0
    raw_model: Any = None

    def summary(self) -> str:
        lines = [
            f"=== {self.model_type} Survival Model ===",
            f"관측수: {self.n_obs}, 사건수: {self.n_events}",
            f"C-index: {self.concordance_index:.4f}",
        ]
        if self.log_likelihood is not None:
            lines.append(f"Log-likelihood: {self.log_likelihood:.2f}")
        if self.aic is not None:
            lines.append(f"AIC: {self.aic:.2f}")
        if self.bic is not None:
            lines.append(f"BIC: {self.bic:.2f}")
        if self.ancillary:
            for k, v in self.ancillary.items():
                lines.append(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")
        if self.coefficients is not None:
            ratio_name = "TR" if self.time_ratios is not None else "HR"
            ratios = self.time_ratios if self.time_ratios is not None else self.hazard_ratios
            lines.append(f"\n계수 (coef / {ratio_name} / p):")
            for name in self.coefficients.index:
                coef = self.coefficients[name]
                ratio = ratios[name] if ratios is not None else np.exp(coef)
                p = self.p_values[name] if self.p_values is not None else float("nan")
                lines.append(f"  {name:16} {coef:+.4f}  {ratio_name}={ratio:.3f}  p={p:.4f}")
        if self.feature_importance is not None:
            lines.append("\n변수중요도 (OOB C-index 감소):")
            for name, v in self.feature_importance.items():
                lines.append(f"  {name:16} {v:+.4f}")
        return "\n".join(lines)


def _wald_p_values(coef: np.ndarray, se: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        z = coef / se
    return 2.0 * stats.norm.sf(np.abs(z))


def _as_binary_events(values) -> np.ndarray:
    """사건 지표를 0/1 정수로. 0/1 이외 값(0.5, 2 등)은 잘라내지 않고 거부한다."""
    arr = np.asarray(values)
    if arr.dtype == np.bool_:
        return arr.astype(int)
    num = pd.to_numeric(pd.Series(arr.ravel()), errors="coerce").to_numpy(dtype=float)
    if np.isnan(num).any() or not np.isin(num, (0.0, 1.0)).all():
        bad = sorted({str(v) for v in arr.ravel()[~np.isin(num, (0.0, 1.0))]})[:5]
        raise ValueError(f"event 는 0/1 이어야 합니다 (발견된 값: {bad}).")
    return num.astype(int).reshape(arr.shape)


def _parse_survival_target(y, n: int) -> tuple[np.ndarray, np.ndarray]:
    """y 를 (durations, events) 로 정규화.

    허용 형식: (durations, events) 튜플, ['duration','event'] DataFrame,
    두 필드를 가진 numpy structured array (scikit-survival 형식: event, time).
    """
    if y is None:
        raise ValueError("y 가 필요합니다: (durations, events) 또는 DataFrame.")
    if isinstance(y, pd.DataFrame):
        cols = {c.lower(): c for c in y.columns}
        dcol = cols.get("duration") or cols.get("time")
        ecol = cols.get("event") or cols.get("status")
        if dcol is None or ecol is None:
            raise ValueError("DataFrame y 에는 duration/event 열이 있어야 합니다.")
        d, e = y[dcol].to_numpy(float), y[ecol].to_numpy()
    elif isinstance(y, np.ndarray) and y.dtype.names and len(y.dtype.names) == 2:
        f0, f1 = y.dtype.names
        if y.dtype[f0] == np.bool_:          # scikit-survival: (event, time)
            e, d = y[f0], y[f1].astype(float)
        else:
            d, e = y[f0].astype(float), y[f1]
    else:
        d, e = (np.asarray(a) for a in y)
        d = d.astype(float)
    if len(d) != n or len(e) != n:
        raise ValueError(f"y 길이({len(d)})가 X 행 수({n})와 다릅니다.")
    if np.any(d <= 0):
        raise ValueError("duration 은 0보다 커야 합니다.")
    return d, _as_binary_events(e)


# ======================================================================
# Kaplan-Meier (비모수)
# ======================================================================
class KaplanMeier:
    """비모수 생존함수 추정."""

    def __init__(self):
        self.timeline_: Optional[np.ndarray] = None
        self.survival_: Optional[np.ndarray] = None
        self.label_: str = "all"

    def fit(self, durations, events, label: str = "all") -> KaplanMeier:
        durations = np.asarray(durations, dtype=float)
        events = np.asarray(events, dtype=int)
        self.label_ = label

        uniq_times, inverse = np.unique(durations, return_inverse=True)
        deaths = np.bincount(inverse, weights=events, minlength=len(uniq_times))
        counts = np.bincount(inverse, minlength=len(uniq_times))
        at_risk = counts[::-1].cumsum()[::-1]
        with np.errstate(divide="ignore", invalid="ignore"):
            factor = np.where(at_risk > 0, 1.0 - deaths / at_risk, 1.0)
        self.timeline_ = uniq_times
        self.survival_ = np.cumprod(factor)
        return self

    def survival_function(self) -> pd.DataFrame:
        if self.survival_ is None:
            raise RuntimeError("fit()을 먼저 호출하세요.")
        return pd.DataFrame(
            {self.label_: self.survival_},
            index=pd.Index(self.timeline_, name="timeline"),
        )

    def predict(self, times) -> np.ndarray:
        """임의 시점의 생존확률 (계단함수)."""
        if self.survival_ is None:
            raise RuntimeError("fit()을 먼저 호출하세요.")
        t = np.atleast_1d(np.asarray(times, dtype=float))
        pos = np.searchsorted(self.timeline_, t, side="right") - 1
        return np.where(pos >= 0, self.survival_[np.clip(pos, 0, None)], 1.0)

    def median_survival_time(self) -> float:
        if self.survival_ is None:
            raise RuntimeError("fit()을 먼저 호출하세요.")
        below = np.where(self.survival_ <= 0.5)[0]
        if len(below) == 0:
            return float("inf")  # 중앙생존시간 미도달
        return float(self.timeline_[below[0]])


# ======================================================================
# Cox PH (준모수)
# ======================================================================
class CoxModel:
    """
    Cox Proportional Hazards Model.

    h(t|x) = h₀(t) × exp(x'β)

    Breslow 부분우도를 해석적 그래디언트·헤시안으로 최적화하고,
    관측 정보행렬의 역행렬로 표준오차를 계산한다.

    Example:
        >>> cox = CoxModel(duration_col="duration", event_col="event")
        >>> result = cox.fit(df, covariates=["roa", "debt_ratio"])
        >>> print(result.summary())
    """

    def __init__(
        self,
        duration_col: str = "duration",
        event_col: str = "event",
        penalizer: float = 0.0,
    ):
        self.duration_col = duration_col
        self.event_col = event_col
        self.penalizer = penalizer
        self.fitted_ = None
        self.covariates_: Optional[list[str]] = None
        self.beta_: Optional[np.ndarray] = None
        self.means_: Optional[np.ndarray] = None
        self.variance_matrix_: Optional[np.ndarray] = None
        self.baseline_times_: Optional[np.ndarray] = None
        self.baseline_cumhaz_: Optional[np.ndarray] = None
        self._train: Optional[tuple[np.ndarray, np.ndarray, np.ndarray]] = None

    # --- Breslow 부분우도 구성요소 ---
    @staticmethod
    def _risk_set_terms(beta, X, durations, events):
        """사건 관측별 위험집합 합 S0, S1, S2 와 정렬 정보를 반환."""
        order = np.argsort(-durations, kind="stable")      # 큰 시간부터
        d_sorted = durations[order]
        e_sorted = events[order]
        X_sorted = X[order]
        lp = X_sorted @ beta
        w = np.exp(lp - lp.max())                            # 수치 안정 (상수배 무관)
        cum_w = np.cumsum(w)
        cum_wx = np.cumsum(X_sorted * w[:, None], axis=0)
        cum_wxx = np.cumsum(np.einsum("ni,nj->nij", X_sorted, X_sorted) * w[:, None, None], axis=0)
        # 동일 시간 그룹의 마지막 위치 = 위험집합 (T_j >= t) 누적 끝
        end = np.searchsorted(-d_sorted, -d_sorted, side="right") - 1
        ev = e_sorted == 1
        return {
            "lp": lp[ev] - lp.max(),
            "x": X_sorted[ev],
            "S0": cum_w[end][ev],
            "S1": cum_wx[end][ev],
            "S2": cum_wxx[end][ev],
            "t": d_sorted[ev],
        }

    def _nll_grad_hess(self, beta, X, durations, events):
        r = self._risk_set_terms(beta, X, durations, events)
        xbar = r["S1"] / r["S0"][:, None]
        nll = -np.sum(r["lp"] - np.log(r["S0"]))
        grad = -np.sum(r["x"] - xbar, axis=0)
        hess = np.sum(r["S2"] / r["S0"][:, None, None]
                      - np.einsum("ni,nj->nij", xbar, xbar), axis=0)
        if self.penalizer > 0:
            nll += 0.5 * self.penalizer * np.sum(beta ** 2)
            grad = grad + self.penalizer * beta
            hess = hess + self.penalizer * np.eye(len(beta))
        return nll, grad, hess

    def fit(self, df: pd.DataFrame, covariates: list[str]) -> SurvivalResult:
        self.covariates_ = list(covariates)
        durations = df[self.duration_col].to_numpy(dtype=float)
        events = _as_binary_events(df[self.event_col].to_numpy())
        X = df[covariates].to_numpy(dtype=float)

        self.means_ = X.mean(axis=0)
        Xc = X - self.means_

        res = optimize.minimize(
            lambda b: self._nll_grad_hess(b, Xc, durations, events)[0],
            np.zeros(X.shape[1]),
            jac=lambda b: self._nll_grad_hess(b, Xc, durations, events)[1],
            hess=lambda b: self._nll_grad_hess(b, Xc, durations, events)[2],
            method="trust-exact",
            options={"gtol": 1e-8, "maxiter": 200},
        )
        beta = res.x
        self.beta_ = beta
        self.fitted_ = res

        nll, _, hess = self._nll_grad_hess(beta, Xc, durations, events)
        self.variance_matrix_ = np.linalg.pinv(hess)
        se = np.sqrt(np.clip(np.diag(self.variance_matrix_), 0, None))

        loglik = -nll
        n_events = int(events.sum())
        k = len(beta)
        risk_scores = Xc @ beta
        self._train = (Xc, durations, events)
        self._fit_baseline(Xc, durations, events)

        coef = pd.Series(beta, index=covariates)
        return SurvivalResult(
            model_type="Cox",
            coefficients=coef,
            standard_errors=pd.Series(se, index=covariates),
            hazard_ratios=np.exp(coef),
            p_values=pd.Series(_wald_p_values(beta, se), index=covariates),
            concordance_index=concordance_index(durations, events, risk_scores),
            log_likelihood=loglik,
            aic=2 * k - 2 * loglik,
            bic=k * np.log(max(n_events, 1)) - 2 * loglik,
            n_obs=len(df),
            n_events=n_events,
            raw_model=self,
        )

    def _fit_baseline(self, Xc, durations, events):
        """Breslow 기저 누적위험 H₀(t) = Σ_{t_i ≤ t} d_i / Σ_{j∈R(t_i)} exp(x_j'β)."""
        w = np.exp(Xc @ self.beta_)
        times = np.unique(durations[events == 1])
        order = np.argsort(durations)
        d_sorted, w_sorted = durations[order], w[order]
        risk = np.cumsum(w_sorted[::-1])[::-1]              # T_j >= d_sorted[i]
        start = np.searchsorted(d_sorted, times, side="left")
        deaths = np.array([np.sum((durations == t) & (events == 1)) for t in times])
        self.baseline_times_ = times
        self.baseline_cumhaz_ = np.cumsum(deaths / risk[start])

    def _center(self, X: pd.DataFrame) -> np.ndarray:
        if self.beta_ is None:
            raise RuntimeError("fit()을 먼저 호출하세요.")
        return X[self.covariates_].to_numpy(dtype=float) - self.means_

    def predict_partial_hazard(self, X: pd.DataFrame) -> np.ndarray:
        """exp(x'β) 부분위험 (공변량 평균 중심화 기준)."""
        return np.exp(self._center(X) @ self.beta_)

    def predict_survival_function(self, X: pd.DataFrame, times) -> np.ndarray:
        """Ŝ(t|x) = exp(−H₀(t)·exp(x'β)). 반환 형상 (n_obs, n_times)."""
        t = np.atleast_1d(np.asarray(times, dtype=float))
        pos = np.searchsorted(self.baseline_times_, t, side="right") - 1
        h0 = np.where(pos >= 0, self.baseline_cumhaz_[np.clip(pos, 0, None)], 0.0)
        return np.exp(-np.outer(self.predict_partial_hazard(X), h0))

    def schoenfeld_residuals(self) -> pd.DataFrame:
        """사건 관측별 Schoenfeld 잔차 r_k = x_k − x̄(t_k). 인덱스는 사건시간."""
        if self._train is None:
            raise RuntimeError("fit()을 먼저 호출하세요.")
        Xc, durations, events = self._train
        r = self._risk_set_terms(self.beta_, Xc, durations, events)
        resid = r["x"] - r["S1"] / r["S0"][:, None]
        out = pd.DataFrame(resid, columns=self.covariates_,
                           index=pd.Index(r["t"], name="event_time"))
        return out.sort_index()

    def check_proportional_hazards(
        self, time_transform: Literal["rank", "identity", "log", "km"] = "rank"
    ) -> pd.DataFrame:
        """비례위험 가정 검정 (Grambsch & Therneau 1994, 공변량별 근사 검정).

        척도화 Schoenfeld 잔차 r*_k = d · V · r_k 와 변환시간 g(t_k) 의 선형추세를 검정한다.
            T_j = (Σ (g_k − ḡ) r*_kj)² / (d · V_jj · Σ (g_k − ḡ)²)  ~  χ²(1)

        Args:
            time_transform: 'rank'(사건시간 순위, 기본) | 'identity' | 'log' | 'km'(1−KM)

        Returns:
            index=공변량, columns=['test_statistic', 'p', '-log2(p)'].
            p 가 작으면 해당 공변량의 효과가 시간에 따라 변한다(비례위험 위반).
        """
        resid = self.schoenfeld_residuals()
        d = len(resid)
        if d < 3:
            raise ValueError("사건이 3건 미만이면 검정할 수 없습니다.")
        V = self.variance_matrix_
        scaled = d * resid.to_numpy() @ V
        t = resid.index.to_numpy(dtype=float)
        if time_transform == "rank":
            g = stats.rankdata(t)
        elif time_transform == "identity":
            g = t
        elif time_transform == "log":
            g = np.log(t)
        elif time_transform == "km":
            _, durations, events = self._train
            g = 1.0 - KaplanMeier().fit(durations, events).predict(t)
        else:
            raise ValueError(f"알 수 없는 time_transform: {time_transform}")
        gc = g - g.mean()
        se2 = np.diag(V)
        T = (gc @ scaled) ** 2 / d / se2 / np.sum(gc ** 2)
        p = stats.chi2.sf(T, df=1)
        with np.errstate(divide="ignore"):
            nlog2 = -np.log2(p)
        return pd.DataFrame(
            {"test_statistic": T, "p": p, "-log2(p)": nlog2},
            index=pd.Index(self.covariates_, name="covariate"),
        )


# ======================================================================
# AFT (모수) — MLE
# ======================================================================
def _eps_logpdf_logsf(z: np.ndarray, dist: str):
    """표준 오차분포 ε 의 log f(z), log S(z). log T = μ + σ ε."""
    if dist == "weibull":           # ε ~ 최소 극치(Gumbel-min)
        ez = np.exp(np.clip(z, -700, 700))
        return z - ez, -ez
    if dist == "lognormal":
        return stats.norm.logpdf(z), stats.norm.logsf(z)
    if dist == "loglogistic":
        l1p = np.logaddexp(0.0, z)
        return z - 2.0 * l1p, -l1p
    raise ValueError(f"지원하지 않는 분포: {dist}")


def _eps_dlogpdf_dlogsf(z: np.ndarray, dist: str):
    """d log f / dz, d log S / dz."""
    if dist == "weibull":
        ez = np.exp(np.clip(z, -700, 700))
        return 1.0 - ez, -ez
    if dist == "lognormal":
        return -z, -np.exp(stats.norm.logpdf(z) - stats.norm.logsf(z))
    if dist == "loglogistic":
        sig = stats.logistic.cdf(z)
        return 1.0 - 2.0 * sig, -sig
    raise ValueError(f"지원하지 않는 분포: {dist}")


_EPS_MEDIAN = {"weibull": np.log(np.log(2.0)), "lognormal": 0.0, "loglogistic": 0.0}


def _hessian_from_gradient(grad, x: np.ndarray, rel_step: float = 1e-5) -> np.ndarray:
    """해석적 그래디언트의 중심차분으로 헤시안 근사 (대칭화)."""
    k = len(x)
    h = rel_step * np.maximum(np.abs(x), 1.0)
    H = np.empty((k, k))
    for i in range(k):
        e = np.zeros(k)
        e[i] = h[i]
        H[:, i] = (grad(x + e) - grad(x - e)) / (2 * h[i])
    return 0.5 * (H + H.T)


class AFTModel:
    """Accelerated Failure Time 모형.

    log T = β₀ + x'β + σ·ε,  ε ~ {최소극치(Weibull), 정규(Log-normal), 로지스틱(Log-logistic)}

    exp(β_j) 는 시간비(time ratio): 1보다 크면 사건까지의 시간이 늘어난다(위험 감소).
    Weibull AFT 는 형상 k=1/σ 인 Weibull 비례위험 모형과 동치이며 β_AFT = −β_PH / k.

    Example:
        >>> aft = AFTModel("weibull")
        >>> result = aft.fit(df, covariates=["roa", "debt_ratio"])
        >>> aft.predict_median(df.head())
    """

    def __init__(
        self,
        distribution: Distribution = "weibull",
        duration_col: str = "duration",
        event_col: str = "event",
    ):
        if distribution not in _EPS_MEDIAN:
            raise ValueError(f"distribution 은 {list(_EPS_MEDIAN)} 중 하나여야 합니다.")
        self.distribution = distribution
        self.duration_col = duration_col
        self.event_col = event_col
        self.covariates_: Optional[list[str]] = None
        self.params_: Optional[np.ndarray] = None   # [β₀, β..., log σ]
        self.variance_matrix_: Optional[np.ndarray] = None

    def _nll(self, params, X, log_t, events):
        return self._nll_and_grad(params, X, log_t, events)[0]

    def _nll_and_grad(self, params, X, log_t, events):
        mu = params[0] + X @ params[1:-1]
        log_sigma = params[-1]
        sigma = np.exp(log_sigma)
        z = (log_t - mu) / sigma
        logf, logS = _eps_logpdf_logsf(z, self.distribution)
        dlogf, dlogS = _eps_dlogpdf_dlogsf(z, self.distribution)
        is_event = events == 1
        ll = np.where(is_event, logf - log_sigma - log_t, logS)
        dz = np.where(is_event, dlogf, dlogS)          # d ll / dz
        d_mu = -dz / sigma                              # dz/dμ = −1/σ
        d_logsigma = -dz * z - is_event                 # dz/dlogσ = −z
        grad = np.concatenate([[d_mu.sum()], X.T @ d_mu, [d_logsigma.sum()]])
        return -np.sum(ll), -grad

    def fit(self, df: pd.DataFrame, covariates: list[str]) -> SurvivalResult:
        self.covariates_ = list(covariates)
        durations = df[self.duration_col].to_numpy(dtype=float)
        events = _as_binary_events(df[self.event_col].to_numpy())
        if np.any(durations <= 0):
            raise ValueError("AFT 모형은 duration > 0 이 필요합니다.")
        X = df[covariates].to_numpy(dtype=float)
        log_t = np.log(durations)

        x0 = np.concatenate([[log_t.mean()], np.zeros(X.shape[1]),
                             [np.log(max(log_t.std(), 1e-3))]])
        n = len(df)

        def mean_nll(p):                                # 표본 수로 나눠 수렴 기준을 척도 불변으로
            f, g = self._nll_and_grad(p, X, log_t, events)
            return f / n, g / n

        res = optimize.minimize(mean_nll, x0, jac=True, method="BFGS",
                                options={"gtol": 1e-8, "maxiter": 2000})
        if not res.success:
            logger.warning("AFT 최적화 경고: %s", res.message)
        self.params_ = res.x

        H = _hessian_from_gradient(
            lambda p: self._nll_and_grad(p, X, log_t, events)[1], res.x)
        self.variance_matrix_ = np.linalg.pinv(H)
        se_all = np.sqrt(np.clip(np.diag(self.variance_matrix_), 0, None))

        names = ["Intercept", *covariates]
        coef = pd.Series(res.x[:-1], index=names)
        se = pd.Series(se_all[:-1], index=names)
        loglik = -float(res.fun) * n
        k = len(res.x)
        mu = res.x[0] + X @ res.x[1:-1]
        sigma = float(np.exp(res.x[-1]))
        anc = {"distribution": self.distribution, "sigma": sigma}
        if self.distribution == "weibull":
            anc["weibull_shape_k"] = 1.0 / sigma

        return SurvivalResult(
            model_type="AFT",
            coefficients=coef,
            standard_errors=se,
            time_ratios=np.exp(coef),
            p_values=pd.Series(_wald_p_values(coef.to_numpy(), se.to_numpy()), index=names),
            concordance_index=concordance_index(durations, events, -mu),
            log_likelihood=loglik,
            aic=2 * k - 2 * loglik,
            bic=k * np.log(n) - 2 * loglik,
            ancillary=anc,
            n_obs=n,
            n_events=int(events.sum()),
            raw_model=self,
        )

    def _mu_sigma(self, X: pd.DataFrame):
        if self.params_ is None:
            raise RuntimeError("fit()을 먼저 호출하세요.")
        Xv = X[self.covariates_].to_numpy(dtype=float)
        return self.params_[0] + Xv @ self.params_[1:-1], float(np.exp(self.params_[-1]))

    def predict_median(self, X: pd.DataFrame) -> np.ndarray:
        mu, sigma = self._mu_sigma(X)
        return np.exp(mu + sigma * _EPS_MEDIAN[self.distribution])

    def predict_survival_function(self, X: pd.DataFrame, times) -> np.ndarray:
        """Ŝ(t|x). 반환 형상 (n_obs, n_times)."""
        mu, sigma = self._mu_sigma(X)
        t = np.atleast_1d(np.asarray(times, dtype=float))
        z = (np.log(t)[None, :] - mu[:, None]) / sigma
        return np.exp(_eps_logpdf_logsf(z, self.distribution)[1])


# ======================================================================
# Random Survival Forest
# ======================================================================
def _logrank_statistic(times_idx, events, left, n_times):
    """노드 내 분할의 로그순위 통계량 |Z| (Ishwaran 2008 splitrule='logrank')."""
    d = np.bincount(times_idx, weights=events, minlength=n_times)
    c = np.bincount(times_idx, minlength=n_times)
    dl = np.bincount(times_idx, weights=events * left, minlength=n_times)
    cl = np.bincount(times_idx, weights=left, minlength=n_times)
    Y = c[::-1].cumsum()[::-1]
    YL = cl[::-1].cumsum()[::-1]
    mask = (d > 0) & (Y > 1)
    if not np.any(mask):
        return 0.0
    Y, YL, d, dl = Y[mask], YL[mask], d[mask], dl[mask]
    num = np.sum(dl - YL * d / Y)
    var = np.sum(YL / Y * (1 - YL / Y) * (Y - d) / (Y - 1) * d)
    if var <= 0:
        return 0.0
    return abs(num) / np.sqrt(var)


class _SurvivalTree:
    def __init__(self, max_depth, min_samples_leaf, max_features, n_split_candidates, rng):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.n_split_candidates = n_split_candidates
        self.rng = rng
        self.nodes: list = []

    def fit(self, X, t_idx, events, n_grid):
        self.n_grid = n_grid
        self._grow(X, t_idx, events, np.arange(len(t_idx)), depth=0)
        return self

    def _leaf_chf(self, t_idx, events):
        d = np.bincount(t_idx, weights=events, minlength=self.n_grid + 1)
        c = np.bincount(t_idx, minlength=self.n_grid + 1)
        Y = c[::-1].cumsum()[::-1]
        with np.errstate(divide="ignore", invalid="ignore"):
            inc = np.where(Y > 0, d / Y, 0.0)
        return np.cumsum(inc)[1:]          # 위치 1..n_grid ↔ 사건시간 e_0..e_{G-1}

    def _grow(self, X, t_idx, events, rows, depth):
        node_id = len(self.nodes)
        self.nodes.append(None)
        ti, ev = t_idx[rows], events[rows]
        can_split = (
            depth < self.max_depth
            and len(rows) >= 2 * self.min_samples_leaf
            and ev.sum() > 0
        )
        best = None
        if can_split:
            p = X.shape[1]
            feats = self.rng.choice(p, size=min(self.max_features, p), replace=False)
            best_stat = 0.0
            for f in feats:
                vals = X[rows, f]
                uniq = np.unique(vals)
                if len(uniq) < 2:
                    continue
                cand = uniq[:-1]
                if len(cand) > self.n_split_candidates:
                    cand = self.rng.choice(cand, self.n_split_candidates, replace=False)
                for thr in cand:
                    left = (vals <= thr).astype(float)
                    n_left = left.sum()
                    if n_left < self.min_samples_leaf or len(rows) - n_left < self.min_samples_leaf:
                        continue
                    s = _logrank_statistic(ti, ev, left, self.n_grid + 1)
                    if s > best_stat:
                        best_stat, best = s, (f, thr)
        if best is None:
            self.nodes[node_id] = ("leaf", self._leaf_chf(ti, ev))
            return node_id
        f, thr = best
        mask = X[rows, f] <= thr
        left_id = self._grow(X, t_idx, events, rows[mask], depth + 1)
        right_id = self._grow(X, t_idx, events, rows[~mask], depth + 1)
        self.nodes[node_id] = ("split", f, thr, left_id, right_id)
        return node_id

    def predict_chf(self, X):
        out = np.empty((len(X), self.n_grid))
        stack = [(0, np.arange(len(X)))]
        while stack:
            nid, rows = stack.pop()
            node = self.nodes[nid]
            if node[0] == "leaf":
                out[rows] = node[1]
                continue
            _, f, thr, lid, rid = node
            mask = X[rows, f] <= thr
            stack.append((lid, rows[mask]))
            stack.append((rid, rows[~mask]))
        return out


class RSFModel:
    """Random Survival Forest (Ishwaran et al. 2008).

    - 부트스트랩 표본마다 로그순위 분할로 생존나무를 키운다.
    - 잎 노드는 Nelson-Aalen 누적위험함수를 저장하고, 앙상블 평균 CHF 로 예측한다.
    - 위험점수 = 사건시간 격자 위 앙상블 CHF 의 합 (ensemble mortality).
    - OOB C-index 와 OOB 순열 변수중요도를 제공한다.

    Example:
        >>> rsf = RSFModel(n_estimators=200)
        >>> result = rsf.fit(df[["roa", "debt_ratio"]], df[["duration", "event"]])
        >>> result.feature_importance
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 5,
        min_samples_leaf: int = 10,
        max_features: Optional[int] = None,
        n_split_candidates: int = 10,
        n_permutation_repeats: int = 3,
        random_state: int = 42,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.n_split_candidates = n_split_candidates
        self.n_permutation_repeats = n_permutation_repeats
        self.random_state = random_state
        self.trees_: list[_SurvivalTree] = []
        self.event_times_: Optional[np.ndarray] = None
        self.feature_names_: Optional[list[str]] = None
        self.oob_score_: Optional[float] = None
        self.feature_importances_: Optional[pd.Series] = None

    def _as_array(self, X) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            if self.feature_names_ is not None:
                X = X[self.feature_names_]
            return X.to_numpy(dtype=float)
        return np.asarray(X, dtype=float)

    def fit(self, X, y) -> SurvivalResult:
        """
        Args:
            X: 공변량 (DataFrame 또는 2차원 배열)
            y: (durations, events) 튜플, ['duration','event'] DataFrame,
               또는 scikit-survival 형식 structured array
        """
        self.feature_names_ = (list(X.columns) if isinstance(X, pd.DataFrame)
                               else [f"x{i}" for i in range(np.asarray(X).shape[1])])
        Xv = self._as_array(X)
        n, p = Xv.shape
        durations, events = _parse_survival_target(y, n)

        self.event_times_ = np.unique(durations[events == 1])
        if len(self.event_times_) == 0:
            raise ValueError("사건이 하나도 없어 생존 숲을 학습할 수 없습니다.")
        # 격자 인덱스 q = #{사건시간 e_m ≤ T_i} (0..n_grid).
        # 관측 i 는 e_m (m < q) 에서 위험집합에 속하고, 사건이면 e_{q-1} 에서 사망한다.
        # 따라서 위치 q 의 역누적합이 e_{q-1} 의 위험집합 크기가 된다.
        t_idx = np.searchsorted(self.event_times_, durations, side="right")
        n_grid = len(self.event_times_)

        max_features = self.max_features or max(1, int(np.ceil(np.sqrt(p))))
        rng = np.random.default_rng(self.random_state)
        self.trees_ = []
        self._inbag = np.zeros((self.n_estimators, n), dtype=bool)
        for b in range(self.n_estimators):
            boot = rng.integers(0, n, n)
            self._inbag[b, boot] = True
            tree_rng = np.random.default_rng(rng.integers(2**32))
            tree = _SurvivalTree(self.max_depth, self.min_samples_leaf, max_features,
                                 self.n_split_candidates, tree_rng)
            tree.fit(Xv[boot], t_idx[boot], events[boot].astype(float), n_grid)
            self.trees_.append(tree)

        oob_risk, valid = self._oob_risk(Xv)
        self.oob_score_ = concordance_index(durations[valid], events[valid], oob_risk[valid])

        importances = []
        perm_rng = np.random.default_rng(self.random_state + 1)
        for j in range(p):
            drops = []
            for _ in range(self.n_permutation_repeats):
                Xp = Xv.copy()
                Xp[:, j] = perm_rng.permutation(Xp[:, j])
                r, _ = self._oob_risk(Xp)
                drops.append(self.oob_score_ - concordance_index(
                    durations[valid], events[valid], r[valid]))
            importances.append(float(np.mean(drops)))
        self.feature_importances_ = pd.Series(
            importances, index=self.feature_names_, name="importance"
        ).sort_values(ascending=False)

        return SurvivalResult(
            model_type="RSF",
            concordance_index=self.oob_score_,
            feature_importance=self.feature_importances_,
            ancillary={"n_estimators": self.n_estimators, "oob_c_index": self.oob_score_},
            n_obs=n,
            n_events=int(events.sum()),
            raw_model=self,
        )

    def _oob_risk(self, Xv):
        n = len(Xv)
        acc = np.zeros(n)
        cnt = np.zeros(n)
        for b, tree in enumerate(self.trees_):
            oob = ~self._inbag[b]
            if not oob.any():
                continue
            acc[oob] += tree.predict_chf(Xv[oob]).sum(axis=1)
            cnt[oob] += 1
        valid = cnt > 0
        risk = np.where(valid, acc / np.maximum(cnt, 1), np.nan)
        return risk, valid

    def _check_fitted(self):
        if not self.trees_:
            raise RuntimeError("fit()을 먼저 호출하세요.")

    def predict_cumulative_hazard(self, X) -> np.ndarray:
        """앙상블 누적위험함수, 형상 (n_obs, len(event_times_))."""
        self._check_fitted()
        Xv = self._as_array(X)
        return np.mean([t.predict_chf(Xv) for t in self.trees_], axis=0)

    def predict_risk(self, X) -> np.ndarray:
        """위험점수 (앙상블 mortality). 높을수록 고위험."""
        return self.predict_cumulative_hazard(X).sum(axis=1)

    def predict_survival_function(self, X, times=None) -> np.ndarray:
        """Ŝ(t|x) = exp(−Ĥ(t|x)). times 미지정 시 학습 사건시간 격자."""
        chf = self.predict_cumulative_hazard(X)
        if times is None:
            return np.exp(-chf)
        t = np.atleast_1d(np.asarray(times, dtype=float))
        pos = np.searchsorted(self.event_times_, t, side="right") - 1
        h = np.where(pos[None, :] >= 0, chf[:, np.clip(pos, 0, None)], 0.0)
        return np.exp(-h)

    def feature_importance(self) -> pd.Series:
        """OOB 순열 변수중요도 (변수를 섞었을 때 OOB C-index 감소량)."""
        self._check_fitted()
        return self.feature_importances_


# ======================================================================
# 모형 비교
# ======================================================================
def compare_survival_models(
    results: list[SurvivalResult],
) -> pd.DataFrame:
    """C-index, AIC, BIC 한 테이블 비교.

    주의: Cox 의 로그우도는 부분우도이므로 AFT(완전우도)와 AIC 를 직접 비교하면 안 된다.
    """
    rows = []
    for r in results:
        rows.append({
            "model": r.model_type,
            "c_index": r.concordance_index,
            "log_likelihood": r.log_likelihood,
            "aic": r.aic,
            "bic": r.bic,
            "n_obs": r.n_obs,
            "n_events": r.n_events,
        })
    return pd.DataFrame(rows)
