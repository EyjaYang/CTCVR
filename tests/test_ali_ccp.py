import unittest

from src.data.ali_ccp import (
    DIN_TARGET_PAIRS,
    FEATURE_GROUPS,
    FIELD_IDS,
    USER_HISTORY_FIELDS,
    parse_common,
    parse_features,
    parse_sample,
)


class ParserTests(unittest.TestCase):
    def test_preserves_multiple_values_and_weights(self):
        blob = b"210\x029066325\x031.0\x01210\x029092334\x030.5"
        self.assertEqual(
            parse_features(blob), {"210": [("9066325", 1.0), ("9092334", 0.5)]}
        )

    def test_sample_keeps_labels_separate_from_features(self):
        sample = parse_sample(b"24233,1,0,key,1,205\x024216225\x031.0\n")
        self.assertEqual((sample.click, sample.conversion), (1, 0))
        self.assertEqual(sample.features, {"205": [("4216225", 1.0)]})

    def test_chain_anomaly_is_preserved_for_audit(self):
        sample = parse_sample(b"s,0,1,key,0,\n")
        self.assertEqual((sample.click, sample.conversion), (0, 1))

    def test_count_mismatch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "feature_num mismatch"):
            parse_common(b"key,2,101\x02431970\x031.0\n")

    def test_non_finite_weights_are_rejected(self):
        for value in [b"nan", b"inf", b"-inf"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_features(b"101\x02user\x03" + value)

    def test_bad_delimiters_and_empty_ids_are_rejected(self):
        for blob in [b"101:user:1", b"\x02user\x031", b"101\x02\x031"]:
            with self.subTest(blob=blob), self.assertRaises(ValueError):
                parse_features(blob)

    def test_non_binary_label_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "binary"):
            parse_sample(b"s,2,0,key,0,\n")

    def test_zero_features_and_crlf(self):
        self.assertEqual(parse_common(b"key,0,\r\n").features, {})

    def test_feature_groups_partition_all_23_fields(self):
        all_grouped = [fid for group in FEATURE_GROUPS.values() for fid in group]
        self.assertEqual(len(all_grouped), len(FIELD_IDS))
        self.assertEqual(set(all_grouped), set(FIELD_IDS))
        self.assertEqual(tuple(hist for hist, _ in DIN_TARGET_PAIRS), USER_HISTORY_FIELDS)
        for hist_f, target_f in DIN_TARGET_PAIRS:
            self.assertIn(hist_f, FEATURE_GROUPS["user"])
            self.assertIn(target_f, FEATURE_GROUPS["item"])


if __name__ == "__main__":
    unittest.main()
