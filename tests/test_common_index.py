from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.check_common_join import check_source
from src.data.common_index import build_common_index, check_index_source, open_common_index
from src.data.protocol import load_protocol


class CommonIndexTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.index = self.root / "keys.sqlite3"
        self.train_common = self.root / "common_features_train.csv"
        self.test_common = self.root / "common_features_test.csv"
        self.train_common.write_bytes(b"extra,0,\r\nshared,1,101\x02user\x031\nblank,0,")
        self.test_common.write_bytes(b"shared,0,\n")
        self.config = load_protocol(Path(__file__).resolve().parents[1] / "configs/data_v1.json")
        self.config["subset"]["keep_buckets"] = self.config["subset"]["bucket_count"]

    def test_lookup_uses_binary_offsets_and_joins_within_source(self):
        (self.root / "sample_skeleton_train.csv").write_bytes(
            b"1,1,0,shared,0,\n2,0,0,shared,0,\n3,0,0,blank,0,\n4,0,1,absent,0,\n5,0,0,absent,0,\n"
        )
        (self.root / "sample_skeleton_test.csv").write_bytes(b"1,0,0,shared,0,\n")
        build_common_index(self.root, self.index)
        with closing(open_common_index(self.index)) as db:
            train = check_source(db, self.root, "train", self.config, 5)
            test = check_source(db, self.root, "test", self.config, 1)
        self.assertEqual(train["indexed_common_rows"], 3)
        self.assertEqual(train["matched_examples"][0]["common_line"], 2)
        self.assertEqual(train["distinct_missing_keys"], 1)
        self.assertEqual(train["counts"]["quarantined"], 1)
        self.assertEqual(sum(p["matched"] for p in train["partitions"].values()), 3)
        self.assertEqual(sum(p["missing_user_field"] for p in train["partitions"].values()), 1)
        self.assertEqual(test["partitions"]["test"]["missing_user_field"], 1)

    def test_duplicate_reports_both_lines_and_does_not_publish_index(self):
        self.test_common.write_bytes(b"shared,0,\nshared,0,\n")
        with self.assertRaisesRegex(ValueError, r"common_features_test.csv:2: .*first at line 1"):
            build_common_index(self.root, self.index)
        self.assertFalse(self.index.exists())

    def test_changed_source_rejects_old_offsets(self):
        build_common_index(self.root, self.index)
        self.train_common.write_bytes(b"changed,0,\n")
        with closing(open_common_index(self.index)) as db:
            with self.assertRaisesRegex(ValueError, "different source"):
                check_index_source(db, self.train_common, "train")


if __name__ == "__main__":
    unittest.main()
