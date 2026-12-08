"""run_pipeline.py 통합 테스트(더미자료)."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from analysis.config import ConfigError, PipelineConfig
from analysis.run_pipeline import build_demo_firms, main, run_pipeline


class TestDemoPipeline(unittest.TestCase):
    def test_demo_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = PipelineConfig(censor_date="2022-06-30", output_dir=Path(tmp))
            result = run_pipeline(cfg, demo=True)
            self.assertGreater(result["classification"]["n_semiconductor"], 0)
            self.assertGreater(result["panel_rows"], 0)
            for name in (
                "ksic_classified.csv",
                "sample_flow.csv",
                "sample_flow.md",
                "survival_panel.csv",
                "run_log.txt",
            ):
                self.assertTrue((Path(tmp) / name).exists(), name)
            flow = pd.read_csv(Path(tmp) / "sample_flow.csv")
            self.assertEqual(flow.iloc[0]["단계ID"], "S0")

    def test_demo_includes_boundary_cases(self):
        firms = build_demo_firms()
        self.assertIn("26121", firms["ksic_code"].tolist())
        self.assertIn("29272", firms["ksic_code"].tolist())
        self.assertIn("26224", firms["ksic_code"].tolist())

    def test_cli_returns_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            code = main(
                ["--demo", "--censor-date", "2022-06-30", "--outdir", tmp]
            )
            self.assertEqual(code, 0)

    def test_cli_without_censor_date_fails(self):
        with self.assertRaises(SystemExit):
            main(["--demo"])

    def test_raw_missing_columns_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw.csv"
            pd.DataFrame({"company": ["A"], "code": ["26111"]}).to_csv(raw, index=False)
            cfg = PipelineConfig(censor_date="2022-06-30", output_dir=Path(tmp) / "out")
            with self.assertRaises(ConfigError):
                run_pipeline(cfg, raw_path=raw)


if __name__ == "__main__":
    unittest.main()
