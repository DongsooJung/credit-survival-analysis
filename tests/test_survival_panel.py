"""survival_panel.py 단위 테스트 — 검열일 함정과 start-stop 구조."""

import datetime as dt
import unittest

import pandas as pd

from analysis.survival_panel import (
    MissingCensorDateError,
    PanelReport,
    SurvivalPanelError,
    build_start_stop_panel,
    collapse_to_firm_level,
    to_survival_format_explicit,
    validate_start_stop,
)


def firms_df(records):
    return pd.DataFrame(
        records,
        columns=["firm_id", "obs_start", "obs_end", "closure_date"],
    )


class TestExplicitCensor(unittest.TestCase):
    def test_censor_required(self):
        df = firms_df([["A", "2019-01-01", "2022-06-30", None]])
        with self.assertRaises(MissingCensorDateError):
            to_survival_format_explicit(df, censor_date=None)

    def test_censor_not_pulled_to_last_event(self):
        """사건이 2019년에만 있어도 검열일 2022-06-30 까지 생존으로 계산한다."""
        df = firms_df(
            [
                ["A", "2019-01-01", "2022-06-30", "2019-06-01"],
                ["B", "2019-01-01", "2022-06-30", None],
            ]
        )
        out = to_survival_format_explicit(df, censor_date="2022-06-30")
        row_b = out[out["firm_id"] == "B"].iloc[0]
        self.assertEqual(row_b["event"], 0)
        self.assertEqual(row_b["end"], dt.date(2022, 6, 30))
        self.assertGreater(row_b["duration"], 1200)

    def test_event_after_censor_is_censored(self):
        df = firms_df([["A", "2020-01-01", "2022-06-30", "2023-01-01"]])
        out = to_survival_format_explicit(df, censor_date="2022-06-30")
        self.assertEqual(out.iloc[0]["event"], 0)
        self.assertEqual(out.iloc[0]["end"], dt.date(2022, 6, 30))

    def test_event_on_censor_date_counts(self):
        df = firms_df([["A", "2020-01-01", "2022-06-30", "2022-06-30"]])
        out = to_survival_format_explicit(df, censor_date="2022-06-30")
        self.assertEqual(out.iloc[0]["event"], 1)

    def test_missing_start_counted(self):
        df = firms_df([["A", None, "2022-06-30", None], ["B", "2020-01-01", None, None]])
        out = to_survival_format_explicit(df, censor_date="2022-06-30")
        self.assertEqual(len(out), 1)
        self.assertEqual(out.attrs["report"]["skipped_missing_start"], 1)


class TestStartStop(unittest.TestCase):
    def test_censor_required(self):
        df = firms_df([["A", "2019-01-01", "2022-06-30", None]])
        with self.assertRaises(MissingCensorDateError):
            build_start_stop_panel(df, censor_date=None)

    def test_yearly_split_and_event_interval(self):
        df = firms_df([["A", "2019-03-15", "2022-06-30", "2021-08-15"]])
        panel = build_start_stop_panel(df, censor_date="2022-06-30")
        self.assertEqual(len(panel), 3)
        self.assertEqual(panel["event"].sum(), 1)
        event_row = panel[panel["event"] == 1].iloc[0]
        self.assertEqual(event_row["t0"], dt.date(2021, 1, 1))
        self.assertEqual(event_row["t1"], dt.date(2021, 8, 15))
        self.assertEqual(panel["t1"].max(), dt.date(2021, 8, 15))

    def test_left_truncation_interval(self):
        df = firms_df([["A", "2019-07-01", "2020-06-30", None]])
        panel = build_start_stop_panel(df, censor_date="2022-06-30")
        self.assertEqual(panel.iloc[0]["t0"], dt.date(2019, 7, 1))
        self.assertEqual(panel.iloc[0]["t1"], dt.date(2020, 1, 1))

    def test_censored_panel_ends_at_censor(self):
        df = firms_df([["A", "2021-01-01", None, None]])
        panel = build_start_stop_panel(df, censor_date="2022-06-30")
        self.assertEqual(panel["t1"].max(), dt.date(2022, 6, 30))
        self.assertEqual(panel["event"].sum(), 0)

    def test_event_at_start_is_skipped_and_counted(self):
        df = firms_df([["A", "2021-01-01", None, "2021-01-01"]])
        report = PanelReport()
        with self.assertRaises(SurvivalPanelError):
            build_start_stop_panel(df, censor_date="2022-06-30", report=report)
        self.assertEqual(report.event_at_start, 1)

    def test_covariates_merge_by_interval_year(self):
        df = firms_df([["A", "2020-01-01", "2021-12-31", None]])
        cov = pd.DataFrame(
            {"firm_id": ["A", "A"], "obs_year": [2020, 2021], "debt_ratio": [0.4, 0.5]}
        )
        panel = build_start_stop_panel(df, covariates=cov, censor_date="2022-06-30")
        by_year = dict(zip(panel["interval_year"], panel["debt_ratio"]))
        self.assertAlmostEqual(by_year[2020], 0.4)
        self.assertAlmostEqual(by_year[2021], 0.5)

    def test_validate_detects_overlap(self):
        panel = pd.DataFrame(
            {
                "firm_id": ["A", "A"],
                "t0": [pd.Timestamp("2020-01-01"), pd.Timestamp("2020-06-01")],
                "t1": [pd.Timestamp("2021-01-01"), pd.Timestamp("2020-12-31")],
                "duration_days": [366, 213],
                "event": [0, 0],
            }
        )
        with self.assertRaises(SurvivalPanelError):
            validate_start_stop(panel, censor_date="2022-06-30")

    def test_validate_detects_multiple_events(self):
        panel = pd.DataFrame(
            {
                "firm_id": ["A", "A"],
                "t0": [pd.Timestamp("2020-01-01"), pd.Timestamp("2021-01-01")],
                "t1": [pd.Timestamp("2021-01-01"), pd.Timestamp("2021-06-01")],
                "duration_days": [366, 151],
                "event": [1, 1],
            }
        )
        with self.assertRaises(SurvivalPanelError):
            validate_start_stop(panel, censor_date="2022-06-30")

    def test_validate_reports_gap(self):
        panel = pd.DataFrame(
            {
                "firm_id": ["A", "A"],
                "t0": [pd.Timestamp("2020-01-01"), pd.Timestamp("2021-03-01")],
                "t1": [pd.Timestamp("2021-01-01"), pd.Timestamp("2021-12-31")],
                "duration_days": [366, 305],
                "event": [0, 0],
            }
        )
        report = validate_start_stop(panel, censor_date="2022-06-30")
        self.assertEqual(report["gaps"], 1)
        self.assertEqual(report["overlaps"], 0)

    def test_collapse_to_firm_level(self):
        df = firms_df([["A", "2019-01-01", "2021-06-30", "2020-07-01"]])
        panel = build_start_stop_panel(df, censor_date="2022-06-30")
        firm = collapse_to_firm_level(panel)
        self.assertEqual(len(firm), 1)
        self.assertEqual(firm.iloc[0]["event"], 1)
        self.assertEqual(firm.iloc[0]["n_intervals"], len(panel))
        self.assertEqual(firm.iloc[0]["duration"], panel["duration_days"].sum())


if __name__ == "__main__":
    unittest.main()
