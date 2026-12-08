"""sample_flow.py 단위 테스트."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from analysis.sample_flow import SampleFlow, SampleFlowError


def df(n_firms, n_per_firm=1, events=0):
    rows = []
    for i in range(n_firms):
        for j in range(n_per_firm):
            rows.append(
                {"firm_id": f"F{i:03d}", "obs_year": 2020 + j,
                 "event": 1 if (i < events and j == 0) else 0}
            )
    return pd.DataFrame(rows)


class TestSampleFlow(unittest.TestCase):
    def test_records_and_outputs(self):
        flow = SampleFlow()
        flow.record("S0", df(10, 2, 3))
        flow.record("S5", df(6, 2, 3))
        flow.record("S10", df(5, 2, 2))
        flow.validate()
        self.assertEqual(len(flow.frame()), 3)
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = flow.to_csv(Path(tmp) / "flow.csv")
            md_path = flow.to_markdown(Path(tmp) / "flow.md")
            self.assertTrue(csv_path.exists())
            self.assertTrue(md_path.exists())
            self.assertIn("S5", md_path.read_text(encoding="utf-8"))

    def test_increasing_counts_raise(self):
        flow = SampleFlow()
        flow.record("S0", df(5))
        flow.record("S5", df(7))
        with self.assertRaises(SampleFlowError):
            flow.validate()

    def test_unknown_reason_code_raises(self):
        flow = SampleFlow()
        with self.assertRaises(SampleFlowError):
            flow.record("S2", df(3), reason_code="NOPE")

    def test_apply_filter_counts_excluded(self):
        flow = SampleFlow()
        base = df(4)
        keep = base["firm_id"].isin(["F000", "F001"])
        kept = flow.apply_filter("S2", base, keep, "DUP")
        self.assertEqual(len(kept), 2)
        rec = flow.latest("S2")
        self.assertEqual(rec.n_obs, 2)
        self.assertEqual(rec.excluded_obs, 2)
        self.assertEqual(rec.excluded_firms, 2)

    def test_unknown_stage_raises(self):
        flow = SampleFlow()
        with self.assertRaises(SampleFlowError):
            flow.record("S99", df(1))

    def test_all_thirteen_stages_defined(self):
        from analysis.sample_flow import STAGES

        self.assertEqual(len(STAGES), 13)
        self.assertEqual(STAGES[0].stage_id, "S0")
        self.assertEqual(STAGES[-1].stage_id, "S12")


if __name__ == "__main__":
    unittest.main()
