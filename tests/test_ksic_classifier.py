"""ksic_classifier.py 단위 테스트."""

import unittest

import pandas as pd

from analysis.config import DEFAULT_RULE_PATH
from analysis.ksic_classifier import (
    AmbiguousKsicVersionError,
    EmptyIndustryColumnError,
    EmptySampleError,
    InvalidKsicCodeError,
    MissingIndustryColumnError,
    RuleTable,
    classify_frame,
    filter_semiconductor,
    ksic_section,
    normalize_ksic_code,
    summarize_classification,
)


def make_df(rows):
    return pd.DataFrame(rows, columns=["firm_id", "ksic_code", "ksic_version"])


class TestNormalize(unittest.TestCase):
    def test_plain(self):
        norm = normalize_ksic_code("2611")
        self.assertEqual((norm.code, norm.level, norm.problem), ("2611", 4, None))

    def test_keeps_leading_zero(self):
        norm = normalize_ksic_code("02611")
        self.assertEqual(norm.code, "02611")

    def test_spaces_and_separators(self):
        self.assertEqual(normalize_ksic_code(" 2611.2 ").code, "26112")

    def test_division_letter_prefix(self):
        self.assertEqual(normalize_ksic_code("C2611").code, "2611")

    def test_fullwidth_digits(self):
        self.assertEqual(normalize_ksic_code("２６１１").code, "2611")

    def test_non_numeric(self):
        self.assertEqual(normalize_ksic_code("기타").problem, "non_numeric")

    def test_empty(self):
        self.assertEqual(normalize_ksic_code(None).problem, "empty")
        self.assertEqual(normalize_ksic_code("  ").problem, "empty")

    def test_bad_length(self):
        self.assertEqual(normalize_ksic_code("1").problem, "bad_length")


class TestClassifier(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = RuleTable.load(DEFAULT_RULE_PATH)

    def classify(self, rows, **kwargs):
        return classify_frame(make_df(rows), self.table, **kwargs)

    def test_rule_table_loaded(self):
        self.assertGreater(len(self.table.rules), 40)
        self.assertIn("26292", self.table.ambiguous_codes)

    def test_missing_column_raises(self):
        df = pd.DataFrame({"firm_id": ["A"], "industry": ["26111"]})
        with self.assertRaises(MissingIndustryColumnError):
            classify_frame(df, self.table)

    def test_all_empty_column_raises(self):
        df = make_df([["A", "", "10"], ["B", None, "10"]])
        with self.assertRaises(EmptyIndustryColumnError):
            classify_frame(df, self.table)

    def test_exact_five_digit(self):
        out = classify_frame(
            make_df([["A", "26111", "10"]]), self.table, default_version="10"
        )
        row = out.iloc[0]
        self.assertEqual(row["is_semiconductor"], 1)
        self.assertEqual(row["value_chain_stage"], "M1")
        self.assertEqual(row["vc_rule_id"], "R-M1-002")

    def test_four_digit_prefix(self):
        out = classify_frame(make_df([["A", "2611", "10"]]), self.table, default_version="10")
        self.assertEqual(out.iloc[0]["vc_rule_id"], "R-M1-001")
        self.assertEqual(out.iloc[0]["is_semiconductor"], 1)

    def test_three_digit_umbrella(self):
        out = classify_frame(make_df([["A", "261", "10"]]), self.table, default_version="10")
        self.assertEqual(out.iloc[0]["vc_rule_id"], "R-M1-009")
        self.assertEqual(out.iloc[0]["is_semiconductor"], 1)

    def test_nine_version_class_code(self):
        out = classify_frame(make_df([["A", "26110", "9"]]), self.table, default_version="9")
        self.assertEqual(out.iloc[0]["vc_rule_id"], "R-M1-004")

    def test_five_digit_padded_zero_detected_as_class_level(self):
        out = classify_frame(make_df([["A", "26110", "10"]]), self.table, default_version="10")
        row = out.iloc[0]
        self.assertEqual(row["vc_rule_id"], "R-M1-001")
        self.assertEqual(row["vc_class_level"], 1)

    def test_led_excluded_by_default(self):
        out = classify_frame(make_df([["A", "26121", "10"]]), self.table, default_version="10")
        row = out.iloc[0]
        self.assertEqual(row["is_semiconductor"], 0)
        self.assertEqual(row["vc_boundary_flag"], "LED")
        self.assertEqual(row["vc_action"], "exclude")

    def test_led_included_when_asked(self):
        out = classify_frame(
            make_df([["A", "26121", "10"]]), self.table,
            default_version="10", include_led=True,
        )
        self.assertEqual(out.iloc[0]["is_semiconductor"], 1)
        self.assertEqual(out.iloc[0]["vc_boundary_flag"], "LED_INCLUDED")

    def test_display_equipment_excluded_despite_parent(self):
        out = classify_frame(make_df([["A", "29272", "10"]]), self.table, default_version="10")
        self.assertEqual(out.iloc[0]["is_semiconductor"], 0)
        self.assertEqual(out.iloc[0]["vc_rule_id"], "R-U4-003")

    def test_semiconductor_equipment_included(self):
        out = classify_frame(make_df([["A", "29271", "10"]]), self.table, default_version="10")
        self.assertEqual(out.iloc[0]["is_semiconductor"], 1)
        self.assertEqual(out.iloc[0]["value_chain_stage"], "U4")

    def test_candidate_off_by_default_on_when_requested(self):
        off = classify_frame(make_df([["A", "27212", "10"]]), self.table, default_version="10")
        self.assertEqual(off.iloc[0]["vc_action"], "exclude_candidate")
        on = classify_frame(
            make_df([["A", "27212", "10"]]), self.table,
            default_version="10", include_candidates=True,
        )
        self.assertEqual(on.iloc[0]["is_semiconductor"], 1)
        self.assertEqual(on.iloc[0]["vc_boundary_flag"], "CANDIDATE_INCLUDED")

    def test_smt_board_is_not_semiconductor(self):
        out = classify_frame(make_df([["A", "26224", "10"]]), self.table, default_version="10")
        self.assertEqual(out.iloc[0]["is_semiconductor"], 0)
        self.assertEqual(out.iloc[0]["vc_rule_id"], "R-U3-005")

    def test_unknown_code_labeled(self):
        out = classify_frame(make_df([["A", "99999", "10"]]), self.table, default_version="10")
        row = out.iloc[0]
        self.assertEqual(row["is_semiconductor"], 0)
        self.assertEqual(row["vc_action"], "unclassified")
        self.assertEqual(row["value_chain_stage"], "UNCLASSIFIED")

    def test_two_digit_too_coarse(self):
        out = classify_frame(make_df([["A", "26", "10"]]), self.table, default_version="10")
        row = out.iloc[0]
        self.assertEqual(row["is_semiconductor"], 0)
        self.assertEqual(row["vc_boundary_flag"], "TOO_COARSE")

    def test_non_numeric_invalid(self):
        out = classify_frame(make_df([["A", "기타", "10"]]), self.table, default_version="10")
        self.assertEqual(out.iloc[0]["vc_action"], "invalid")

    def test_non_numeric_strict_raises(self):
        with self.assertRaises(InvalidKsicCodeError):
            classify_frame(
                make_df([["A", "기타", "10"]]), self.table,
                default_version="10", on_invalid="error",
            )

    def test_ambiguous_version_requires_version(self):
        with self.assertRaises(AmbiguousKsicVersionError):
            classify_frame(
                make_df([["A", "26292", ""]]), self.table, default_version=None
            )

    def test_ambiguous_version_resolved_by_column(self):
        out = classify_frame(
            make_df([["A", "26292", "10"], ["B", "26292", "11"]]),
            self.table, default_version=None,
        )
        self.assertEqual(out.iloc[0]["vc_rule_id"], "R-U3-007")
        self.assertEqual(out.iloc[1]["vc_rule_id"], "R-U3-008")

    def test_peer_group_and_section(self):
        out = classify_frame(
            make_df([["A", "26111", "10"], ["B", "26310", "10"], ["C", "46522", "10"]]),
            self.table, default_version="10",
        )
        self.assertEqual(out["peer_group"].tolist(),
                         ["semiconductor_core", "same_2digit_non_semi", "outside"])
        self.assertEqual(out["industry_ksic"].tolist(), ["C", "C", "G"])

    def test_ksic_section(self):
        self.assertEqual(ksic_section("26111"), "C")
        self.assertEqual(ksic_section("4652"), "G")
        self.assertIsNone(ksic_section("ABCD"))
        self.assertIsNone(ksic_section(None))

    def test_filter_semiconductor_empty_raises(self):
        out = classify_frame(make_df([["A", "99999", "10"]]), self.table, default_version="10")
        with self.assertRaises(EmptySampleError):
            filter_semiconductor(out)

    def test_summary_keys(self):
        out = classify_frame(
            make_df([["A", "26111", "10"], ["B", "99999", "10"]]),
            self.table, default_version="10",
        )
        summary = summarize_classification(out)
        self.assertEqual(summary["n_rows"], 2)
        self.assertEqual(summary["n_semiconductor"], 1)
        self.assertEqual(summary["n_unclassified"], 1)


if __name__ == "__main__":
    unittest.main()
