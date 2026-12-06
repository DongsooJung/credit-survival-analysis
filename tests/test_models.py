"""생존모형 단위 테스트.

모든 모형은 numpy·scipy 로 직접 구현되어 있다. 정확성은 두 가지로 검증한다.

1. 참값이 알려진 합성 데이터에서 계수 복원 (Weibull 비례위험, k=1.5).
2. lifelines 0.30 으로 같은 데이터를 적합한 기준값과 대조 (아래 LIFELINES_REF).
   기준값은 개발 환경에서 1회 계산해 고정했으며, CI 는 lifelines 를 설치하지 않는다.
"""
import numpy as np
import pandas as pd
import pytest

import credit_surv
from credit_surv.data_loader import (
    TRUE_COEF,
    load_synthetic_credit_panel,
    to_survival_format,
)
from credit_surv.models import (
    AFTModel,
    CoxModel,
    KaplanMeier,
    RSFModel,
    SurvivalResult,
    brier_score,
    compare_survival_models,
    concordance_index,
    integrated_brier_score,
)

COVS = ["debt_ratio", "roa"]

# lifelines 0.30: CoxPHFitter / WeibullAFTFitter / LogNormalAFTFitter,
# proportional_hazard_test(time_transform="rank"), n_firms=2000, seed=42
LIFELINES_REF = {
    "cox_coef": {"debt_ratio": 0.50275, "roa": -0.31371},
    "cox_se": {"debt_ratio": 0.04239, "roa": 0.04115},
    "cox_loglik": -3978.162,
    "cox_c_index": 0.6601,
    "ph_test_stat": {"debt_ratio": 0.0958, "roa": 0.5515},
    "weibull_coef": {"Intercept": 7.5389, "debt_ratio": -0.3394, "roa": 0.2113},
    "weibull_se": {"Intercept": 0.0331, "debt_ratio": 0.0292, "roa": 0.0278},
    "weibull_rho": 0.4029,          # log k
    "weibull_loglik": -5187.719,
    "lognormal_loglik": -5222.243,
}


@pytest.fixture(scope="module")
def panel():
    return load_synthetic_credit_panel(n_firms=2000, seed=42)


@pytest.fixture(scope="module")
def cox_fit(panel):
    model = CoxModel()
    return model, model.fit(panel, covariates=COVS)


@pytest.fixture(scope="module")
def rsf_fit():
    df = load_synthetic_credit_panel(n_firms=800, seed=3)
    X = df[COVS].assign(noise=np.random.default_rng(0).normal(size=len(df)))
    model = RSFModel(n_estimators=60, random_state=0)
    return df, X, model, model.fit(X, df[["duration", "event"]])


def _brute_force_cindex(d, e, r):
    conc = perm = 0.0
    for i in range(len(d)):
        if e[i] != 1:
            continue
        for j in range(len(d)):
            if d[j] > d[i] or (d[j] == d[i] and e[j] == 0):
                perm += 1
                conc += 1.0 if r[i] > r[j] else 0.5 if r[i] == r[j] else 0.0
    return conc / perm if perm else 0.5


def _non_ph_data(n=1000, seed=0):
    """x1 의 효과가 t=1 에서 +1 → −1 로 바뀌는 비비례위험 데이터 (x2 는 고정 효과)."""
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    t1 = rng.exponential(1.0 / (0.5 * np.exp(x1 + 0.4 * x2)))
    t2 = 1.0 + rng.exponential(1.0 / (0.5 * np.exp(-x1 + 0.4 * x2)))
    duration = np.where(t1 < 1.0, t1, t2)
    return pd.DataFrame({"duration": duration, "event": 1, "x1": x1, "x2": x2})


# ----------------------------------------------------------------------
# 패키지
# ----------------------------------------------------------------------
def test_public_api():
    assert credit_surv.__version__ == "0.2.0"
    for name in ["KaplanMeier", "CoxModel", "AFTModel", "RSFModel",
                 "concordance_index", "integrated_brier_score",
                 "load_synthetic_credit_panel"]:
        assert hasattr(credit_surv, name)


# ----------------------------------------------------------------------
# 합성 데이터
# ----------------------------------------------------------------------
class TestSyntheticData:
    def test_has_required_columns(self, panel):
        for col in ["firm_id", "duration", "event", "roa", "debt_ratio"]:
            assert col in panel.columns

    def test_event_is_binary(self, panel):
        assert set(panel["event"].unique()) <= {0, 1}

    def test_durations_positive(self, panel):
        assert (panel["duration"] > 0).all()

    def test_has_both_events_and_censoring(self, panel):
        assert panel["event"].sum() > 0
        assert (panel["event"] == 0).sum() > 0

    def test_reproducible(self):
        a = load_synthetic_credit_panel(n_firms=100, seed=7)
        b = load_synthetic_credit_panel(n_firms=100, seed=7)
        pd.testing.assert_frame_equal(a, b)


# ----------------------------------------------------------------------
# concordance_index
# ----------------------------------------------------------------------
class TestConcordance:
    def test_perfect_concordance(self):
        d, e, r = np.array([1, 2, 3, 4]), np.ones(4, int), np.array([4, 3, 2, 1])
        assert concordance_index(d, e, r) == pytest.approx(1.0)

    def test_anti_concordance(self):
        d, e, r = np.array([1, 2, 3, 4]), np.ones(4, int), np.array([1, 2, 3, 4])
        assert concordance_index(d, e, r) == pytest.approx(0.0)

    def test_random_near_half(self):
        rng = np.random.default_rng(0)
        d = rng.exponential(10, 500)
        c = concordance_index(d, np.ones(500, int), rng.normal(size=500))
        assert 0.4 < c < 0.6

    def test_tied_event_times_are_not_comparable(self):
        # 두 사건이 같은 시간 → 비교 불가, 남은 쌍 (0,2),(1,2) 만 비교
        d, e, r = np.array([1, 1, 2]), np.array([1, 1, 1]), np.array([5, 0, 1])
        assert concordance_index(d, e, r) == pytest.approx(0.5)

    def test_event_before_censor_at_same_time_is_comparable(self):
        d, e, r = np.array([1, 1]), np.array([1, 0]), np.array([2, 1])
        assert concordance_index(d, e, r) == pytest.approx(1.0)

    def test_matches_brute_force_with_ties(self):
        rng = np.random.default_rng(5)
        d = rng.integers(1, 15, 300).astype(float)
        e = rng.integers(0, 2, 300)
        r = rng.integers(0, 6, 300).astype(float)
        assert concordance_index(d, e, r, chunk_size=37) == pytest.approx(
            _brute_force_cindex(d, e, r))

    def test_no_comparable_pairs(self):
        assert concordance_index([1, 2], [0, 0], [1, 2]) == 0.5

    def test_length_mismatch(self):
        with pytest.raises(ValueError):
            concordance_index([1, 2], [1, 1], [1])


# ----------------------------------------------------------------------
# Kaplan-Meier
# ----------------------------------------------------------------------
class TestKM:
    def test_monotone_decreasing(self, panel):
        km = KaplanMeier().fit(panel["duration"], panel["event"])
        surv = km.survival_function().iloc[:, 0].to_numpy()
        assert np.all(np.diff(surv) <= 1e-12)
        assert 0.0 <= surv[-1] <= surv[0] <= 1.0

    def test_textbook_example(self):
        # 시간 1(사건) 2(검열) 3(사건) 4(사건): S = 3/4, 3/4, 3/4·1/2, 0
        km = KaplanMeier().fit([1, 2, 3, 4], [1, 0, 1, 1])
        np.testing.assert_allclose(km.survival_, [0.75, 0.75, 0.375, 0.0])

    def test_no_events_survival_stays_one(self):
        km = KaplanMeier().fit([1, 2, 3, 4], [0, 0, 0, 0])
        assert np.allclose(km.survival_, 1.0)
        assert km.median_survival_time() == float("inf")

    def test_all_events_reaches_zero(self):
        km = KaplanMeier().fit([1, 2, 3], [1, 1, 1])
        assert km.survival_[-1] == pytest.approx(0.0)
        assert km.median_survival_time() == 2.0

    def test_predict_is_step_function(self):
        km = KaplanMeier().fit([1, 2, 3, 4], [1, 0, 1, 1])
        np.testing.assert_allclose(km.predict([0.5, 1, 2.9, 3, 10]),
                                   [1.0, 0.75, 0.75, 0.375, 0.0])

    def test_unfitted(self):
        with pytest.raises(RuntimeError):
            KaplanMeier().survival_function()


# ----------------------------------------------------------------------
# Cox PH
# ----------------------------------------------------------------------
class TestCoxModel:
    def test_recovers_known_coefficients(self, cox_fit):
        _, result = cox_fit
        for name in COVS:
            assert result.coefficients[name] == pytest.approx(TRUE_COEF[name], abs=0.1)

    def test_matches_lifelines(self, cox_fit):
        _, result = cox_fit
        for name in COVS:
            assert result.coefficients[name] == pytest.approx(
                LIFELINES_REF["cox_coef"][name], abs=1e-4)
            assert result.standard_errors[name] == pytest.approx(
                LIFELINES_REF["cox_se"][name], abs=1e-4)
        assert result.log_likelihood == pytest.approx(LIFELINES_REF["cox_loglik"], abs=1e-2)
        assert result.concordance_index == pytest.approx(
            LIFELINES_REF["cox_c_index"], abs=1e-4)

    def test_hazard_ratio_and_pvalues(self, cox_fit):
        _, result = cox_fit
        assert result.hazard_ratios["debt_ratio"] == pytest.approx(np.exp(0.5), abs=0.15)
        assert (result.p_values < 0.05).all()

    def test_information_criteria(self, cox_fit):
        _, r = cox_fit
        assert r.aic == pytest.approx(2 * 2 - 2 * r.log_likelihood)
        assert r.bic == pytest.approx(2 * np.log(r.n_events) - 2 * r.log_likelihood)

    def test_summary_runs(self, cox_fit):
        s = cox_fit[1].summary()
        assert "Cox" in s and "C-index" in s and "HR=" in s

    def test_predict_partial_hazard(self, cox_fit, panel):
        ph = cox_fit[0].predict_partial_hazard(panel.head(5))
        assert len(ph) == 5 and (ph > 0).all()

    def test_survival_function_is_valid(self, cox_fit, panel):
        S = cox_fit[0].predict_survival_function(panel.head(20), [0, 100, 500, 1000, 1800])
        assert S.shape == (20, 5)
        assert np.allclose(S[:, 0], 1.0)
        assert np.all(np.diff(S, axis=1) <= 1e-12)
        assert np.all((S >= 0) & (S <= 1))

    def test_higher_risk_lower_survival(self, cox_fit):
        X = pd.DataFrame({"debt_ratio": [-1.0, 1.0], "roa": [0.0, 0.0]})
        S = cox_fit[0].predict_survival_function(X, [1000])
        assert S[1, 0] < S[0, 0]

    def test_schoenfeld_residuals_sum_to_zero(self, cox_fit):
        resid = cox_fit[0].schoenfeld_residuals()
        assert len(resid) == cox_fit[1].n_events
        np.testing.assert_allclose(resid.sum().to_numpy(), 0.0, atol=1e-6)

    def test_ph_test_matches_lifelines(self, cox_fit):
        table = cox_fit[0].check_proportional_hazards()
        for name in COVS:
            assert table.loc[name, "test_statistic"] == pytest.approx(
                LIFELINES_REF["ph_test_stat"][name], abs=1e-3)
        assert (table["p"] > 0.05).all()

    @pytest.mark.parametrize("transform", ["rank", "identity", "log", "km"])
    def test_ph_test_detects_violation(self, transform):
        df = _non_ph_data()
        model = CoxModel()
        model.fit(df, ["x1", "x2"])
        table = model.check_proportional_hazards(time_transform=transform)
        assert table.loc["x1", "p"] < 1e-3
        assert table.loc["x1", "test_statistic"] > table.loc["x2", "test_statistic"]

    def test_ph_test_invalid_transform(self, cox_fit):
        with pytest.raises(ValueError):
            cox_fit[0].check_proportional_hazards(time_transform="cubic")

    def test_penalizer_shrinks(self, panel):
        free = CoxModel().fit(panel, COVS).coefficients.abs()
        shrunk = CoxModel(penalizer=200.0).fit(panel, COVS).coefficients.abs()
        assert (shrunk < free).all()

    def test_unfitted(self, panel):
        with pytest.raises(RuntimeError):
            CoxModel().predict_partial_hazard(panel)
        with pytest.raises(RuntimeError):
            CoxModel().schoenfeld_residuals()


# ----------------------------------------------------------------------
# AFT
# ----------------------------------------------------------------------
class TestAFTModel:
    def test_weibull_recovers_ph_equivalent(self, panel):
        """Weibull PH(k=1.5) ⇔ Weibull AFT: β_AFT = −β_PH / k, σ = 1/k."""
        r = AFTModel("weibull").fit(panel, COVS)
        k = 1.5
        assert r.ancillary["weibull_shape_k"] == pytest.approx(k, abs=0.1)
        for name in COVS:
            assert r.coefficients[name] == pytest.approx(-TRUE_COEF[name] / k, abs=0.05)

    def test_weibull_matches_lifelines(self, panel):
        r = AFTModel("weibull").fit(panel, COVS)
        for name, v in LIFELINES_REF["weibull_coef"].items():
            assert r.coefficients[name] == pytest.approx(v, abs=1e-3)
            assert r.standard_errors[name] == pytest.approx(
                LIFELINES_REF["weibull_se"][name], abs=1e-3)
        assert np.log(r.ancillary["weibull_shape_k"]) == pytest.approx(
            LIFELINES_REF["weibull_rho"], abs=1e-3)
        assert r.log_likelihood == pytest.approx(LIFELINES_REF["weibull_loglik"], abs=1e-2)

    def test_lognormal_matches_lifelines(self, panel):
        r = AFTModel("lognormal").fit(panel, COVS)
        assert r.log_likelihood == pytest.approx(LIFELINES_REF["lognormal_loglik"], abs=1e-2)

    def test_aic_prefers_true_distribution(self, panel):
        aic = {d: AFTModel(d).fit(panel, COVS).aic
               for d in ["weibull", "lognormal", "loglogistic"]}
        assert min(aic, key=aic.get) == "weibull"

    @pytest.mark.parametrize("dist", ["weibull", "lognormal", "loglogistic"])
    def test_predictions(self, panel, dist):
        model = AFTModel(dist)
        r = model.fit(panel, COVS)
        assert r.concordance_index > 0.6
        X = pd.DataFrame({"debt_ratio": [-1.0, 1.0], "roa": [0.0, 0.0]})
        med = model.predict_median(X)
        assert med[1] < med[0]                      # 부채비율↑ → 사건까지 시간↓
        S = model.predict_survival_function(X, med)
        np.testing.assert_allclose(np.diag(S), 0.5, atol=1e-6)
        S_grid = model.predict_survival_function(X, [10, 100, 1000])
        assert np.all(np.diff(S_grid, axis=1) < 0)

    def test_summary_uses_time_ratio(self, panel):
        s = AFTModel().fit(panel, COVS).summary()
        assert "TR=" in s and "sigma" in s

    def test_invalid_distribution(self):
        with pytest.raises(ValueError):
            AFTModel("gamma")

    @pytest.mark.parametrize("model", [AFTModel(), CoxModel()])
    def test_rejects_non_binary_event_codes(self, panel, model):
        coded = panel.head(200).assign(event=lambda d: d["event"] * 2)   # 흔한 status=2 코딩
        with pytest.raises(ValueError, match="0/1"):
            model.fit(coded, COVS)

    def test_accepts_boolean_events(self, panel):
        as_bool = panel.assign(event=panel["event"].astype(bool))
        r = AFTModel().fit(as_bool, COVS)
        assert r.n_events == int(panel["event"].sum())

    def test_nonpositive_duration(self, panel):
        bad = panel.head(50).copy()
        bad.loc[bad.index[0], "duration"] = 0.0
        with pytest.raises(ValueError):
            AFTModel().fit(bad, COVS)

    def test_unfitted(self, panel):
        with pytest.raises(RuntimeError):
            AFTModel().predict_median(panel)


# ----------------------------------------------------------------------
# Random Survival Forest
# ----------------------------------------------------------------------
class TestRSFModel:
    def test_oob_c_index(self, rsf_fit):
        _, _, model, result = rsf_fit
        assert result.model_type == "RSF"
        assert result.concordance_index == model.oob_score_
        assert result.concordance_index > 0.6

    def test_importance_ranks_signal_over_noise(self, rsf_fit):
        imp = rsf_fit[3].feature_importance
        assert list(imp.index[:2]) == ["debt_ratio", "roa"]
        assert imp["debt_ratio"] > 0.02
        assert abs(imp["noise"]) < 0.02
        pd.testing.assert_series_equal(rsf_fit[2].feature_importance(), imp)

    def test_prediction_shapes_and_validity(self, rsf_fit):
        df, X, model, _ = rsf_fit
        chf = model.predict_cumulative_hazard(X.head(10))
        assert chf.shape == (10, len(model.event_times_))
        assert np.all(np.diff(chf, axis=1) >= -1e-12)
        S = model.predict_survival_function(X.head(10), [0.0, 100.0, 1000.0])
        assert S.shape == (10, 3)
        assert np.allclose(S[:, 0], 1.0)
        assert np.all((S >= 0) & (S <= 1)) and np.all(np.diff(S, axis=1) <= 1e-12)
        risk = model.predict_risk(X)
        assert concordance_index(df["duration"], df["event"], risk) > 0.6

    def test_target_formats_are_equivalent(self):
        df = load_synthetic_credit_panel(n_firms=200, seed=11)
        X = df[COVS]
        d, e = df["duration"].to_numpy(), df["event"].to_numpy()
        structured = np.array(list(zip(e.astype(bool), d)),
                              dtype=[("event", "?"), ("time", "<f8")])
        kw = dict(n_estimators=5, n_permutation_repeats=1, random_state=1)
        scores = [RSFModel(**kw).fit(X, y).concordance_index
                  for y in [(d, e), df[["duration", "event"]], structured]]
        assert scores[0] == scores[1] == scores[2]

    def test_reproducible(self):
        df = load_synthetic_credit_panel(n_firms=200, seed=11)
        kw = dict(n_estimators=5, n_permutation_repeats=1, random_state=4)
        a = RSFModel(**kw).fit(df[COVS], df[["duration", "event"]])
        b = RSFModel(**kw).fit(df[COVS].to_numpy(), (df["duration"], df["event"]))
        assert a.concordance_index == b.concordance_index

    def test_invalid_targets(self):
        X = np.zeros((3, 1))
        with pytest.raises(ValueError):
            RSFModel().fit(X, None)
        with pytest.raises(ValueError):
            RSFModel().fit(X, ([1, 2, 3], [0, 0, 0]))         # 사건 없음
        with pytest.raises(ValueError):
            RSFModel().fit(X, ([1, 2], [1, 0]))               # 길이 불일치
        with pytest.raises(ValueError):
            RSFModel().fit(X, ([1, 0, 3], [1, 0, 1]))         # duration ≤ 0
        with pytest.raises(ValueError):
            RSFModel().fit(X, ([1, 2, 3], [1, 2, 0]))         # event ∉ {0,1}
        with pytest.raises(ValueError, match="0.5"):
            RSFModel().fit(X, ([1, 2, 3], [1, 0.5, 0]))       # 소수 사건값은 잘라내지 않고 거부
        with pytest.raises(ValueError):
            RSFModel().fit(X, pd.DataFrame({"a": [1, 2, 3], "b": [1, 0, 1]}))

    def test_unfitted(self):
        with pytest.raises(RuntimeError):
            RSFModel().predict_risk(np.zeros((2, 2)))


# ----------------------------------------------------------------------
# Brier score
# ----------------------------------------------------------------------
class TestBrier:
    def test_perfect_prediction_is_zero(self):
        d = np.array([1.0, 2.0, 3.0, 4.0])
        e = np.ones(4, int)
        t = 2.5
        perfect = (d > t).astype(float)
        assert brier_score(d, e, perfect, t) == pytest.approx(0.0)

    def test_uninformative_is_quarter_without_censoring(self):
        d = np.arange(1.0, 11.0)
        assert brier_score(d, np.ones(10, int), np.full(10, 0.5), 5.5) == pytest.approx(0.25)

    def test_cox_beats_km(self, cox_fit, panel):
        times = np.quantile(panel.loc[panel.event == 1, "duration"], [0.1, 0.3, 0.5, 0.7, 0.9])
        km = KaplanMeier().fit(panel["duration"], panel["event"])
        ibs_km = integrated_brier_score(panel["duration"], panel["event"],
                                        np.tile(km.predict(times), (len(panel), 1)), times)
        ibs_cox = integrated_brier_score(
            panel["duration"], panel["event"],
            cox_fit[0].predict_survival_function(panel, times), times)
        assert 0 < ibs_cox < ibs_km < 0.25

    def test_event_weight_uses_left_limit_with_tied_censoring(self):
        # t=1 에 사건 1건과 검열 1건이 같이 기록됨. 사건 가중치는 G(1−)=1 이어야 한다.
        d = np.array([1.0, 1.0, 2.0, 3.0])
        e = np.array([1, 0, 1, 1])
        s = np.array([0.2, 0.9, 0.8, 0.7])
        t = 1.5
        g_t = 0.75                                   # 검열 KM: t=1 에서 위험 4명 중 1명 검열
        manual = (0.2 ** 2 / 1.0 + 0 + (1 - 0.8) ** 2 / g_t + (1 - 0.7) ** 2 / g_t) / 4
        assert brier_score(d, e, s, t) == pytest.approx(manual)

    def test_invalid_times(self):
        with pytest.raises(ValueError):
            integrated_brier_score([1, 2], [1, 1], np.ones((2, 1)), [1.0])
        with pytest.raises(ValueError):
            integrated_brier_score([1, 2], [1, 1], np.ones((2, 2)), [2.0, 1.0])


# ----------------------------------------------------------------------
# to_survival_format / compare
# ----------------------------------------------------------------------
class TestToSurvivalFormat:
    def test_basic_conversion(self):
        df = pd.DataFrame({
            "firm_id": ["A", "B", "C"],
            "obs_start": ["2020-01-01", "2020-01-01", "2020-01-01"],
            "default_date": ["2020-12-31", None, None],
        })
        out = to_survival_format(df, censor_date=pd.Timestamp("2021-12-31"))
        assert set(out.columns) == {"firm_id", "duration", "event"}
        a = out[out["firm_id"] == "A"].iloc[0]
        assert a["event"] == 1
        assert a["duration"] == pytest.approx(365, abs=1)
        assert out[out["firm_id"] == "B"].iloc[0]["event"] == 0


class TestCompare:
    def test_compare_table(self, cox_fit, panel):
        aft = AFTModel().fit(panel, COVS)
        km_dummy = SurvivalResult(model_type="KM", n_obs=100, n_events=40)
        table = compare_survival_models([cox_fit[1], aft, km_dummy])
        assert list(table["model"]) == ["Cox", "AFT", "KM"]
        assert {"c_index", "aic", "bic"} <= set(table.columns)


class TestLoadCreditPanel:
    def test_missing_file_points_to_synthetic(self, tmp_path):
        from credit_surv.data_loader import load_credit_panel
        with pytest.raises(FileNotFoundError, match="load_synthetic_credit_panel"):
            load_credit_panel(data_dir=str(tmp_path))

    def test_filters(self, tmp_path, monkeypatch):
        from credit_surv.data_loader import load_credit_panel
        raw = pd.DataFrame({
            "firm_id": ["A", "B", "C", "D"],
            "industry_ksic": ["C", "F", "G", "C"],
            "obs_year": [2018, 2019, 2020, 2021],
        })
        (tmp_path / "credit_default.parquet").write_bytes(b"")
        monkeypatch.setattr(pd, "read_parquet", lambda path: raw)
        out = load_credit_panel(data_dir=str(tmp_path), industries=["C", "F"],
                                year_range=(2019, 2021))
        assert list(out["firm_id"]) == ["B", "D"]


def test_to_survival_format_default_censor_date():
    df = pd.DataFrame({
        "firm_id": ["A", "B"],
        "obs_start": ["2020-01-01", "2020-01-01"],
        "default_date": ["2020-07-01", None],
    })
    out = to_survival_format(df)
    b = out[out["firm_id"] == "B"].iloc[0]
    assert b["event"] == 0 and b["duration"] == pytest.approx(182)
