from pathlib import Path
import tempfile
import unittest

from scripts.audit_data import audit_file


class AuditTests(unittest.TestCase):
    def test_uncovered_key_is_unverified_not_a_parse_error(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "samples.csv"
            path.write_bytes(b"s,0,1,unseen,0,\n")
            summary, _ = audit_file(path, "sample", 10, ({}, set()))
        self.assertEqual(summary["parse_error_rows"], 0)
        self.assertEqual(summary["chain_anomaly_rows"], 1)
        self.assertEqual(summary["joins"]["unverified_rows"], 1)
        self.assertEqual(summary["issue_examples"]["chain_anomaly"], [{"line": 1, "sample_id": "s"}])
        self.assertEqual(summary["missing_item_id_rows"], 1)

    def test_bad_rows_are_reported_and_later_rows_still_checked(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "common.csv"
            path.write_bytes(b"bad,2,101\x02u\x031\nok,1,101\x02v\x031\n")
            summary, _ = audit_file(path, "common", 10)
        self.assertEqual(summary["rows_read"], 2)
        self.assertEqual(summary["parsed_rows"], 1)
        self.assertEqual(summary["parse_error_rows"], 1)
        self.assertEqual(summary["error_examples"][0]["line"], 1)

    def test_duplicate_common_keys_make_join_ambiguous(self):
        with tempfile.TemporaryDirectory() as folder:
            common = Path(folder) / "common.csv"
            common.write_bytes(b"key,1,101\x02u\x031\nkey,1,101\x02v\x031\n")
            _, lookup = audit_file(common, "common", 10)
            sample = Path(folder) / "samples.csv"
            sample.write_bytes(b"s,1,0,key,1,205\x02item\x031\n")
            summary, _ = audit_file(sample, "sample", 10, lookup)
        self.assertEqual(summary["joins"]["ambiguous_rows"], 1)
        self.assertEqual(summary["joins"]["verified_rows"], 0)


if __name__ == "__main__":
    unittest.main()
