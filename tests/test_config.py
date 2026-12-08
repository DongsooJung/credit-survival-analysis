"""config.py 단위 테스트."""

import datetime as dt
import unittest

from analysis.config import (
    ConfigError,
    MissingCensorDateError,
    PipelineConfig,
    parse_date,
)


class TestConfig(unittest.TestCase):
    def test_censor_date_required(self):
        with self.assertRaises(MissingCensorDateError):
            PipelineConfig(censor_date=None)  # type: ignore[arg-type]

    def test_censor_date_parsed_from_string(self):
        cfg = PipelineConfig(censor_date="2022-06-30")
        self.assertEqual(cfg.censor_date, dt.date(2022, 6, 30))

    def test_censor_date_dotted_string(self):
        cfg = PipelineConfig(censor_date="2022.6.30")
        self.assertEqual(cfg.censor_date, dt.date(2022, 6, 30))

    def test_invalid_version(self):
        with self.assertRaises(ConfigError):
            PipelineConfig(censor_date="2022-06-30", default_ksic_version="12")

    def test_with_overrides_keeps_original(self):
        cfg = PipelineConfig(censor_date="2022-06-30")
        other = cfg.with_overrides(include_led=True)
        self.assertFalse(cfg.include_led)
        self.assertTrue(other.include_led)

    def test_from_mapping_rejects_unknown_key(self):
        with self.assertRaises(ConfigError):
            PipelineConfig.from_mapping({"censor_date": "2022-06-30", "unknown": 1})

    def test_from_mapping_requires_censor(self):
        with self.assertRaises(MissingCensorDateError):
            PipelineConfig.from_mapping({})

    def test_parse_date_rejects_empty(self):
        with self.assertRaises(ConfigError):
            parse_date("", field_name="censor_date")

    def test_rule_path_is_packaged_default(self):
        cfg = PipelineConfig(censor_date="2022-06-30")
        self.assertTrue(str(cfg.rule_path).endswith("semiconductor_value_chain_ksic_rules.csv"))


if __name__ == "__main__":
    unittest.main()
