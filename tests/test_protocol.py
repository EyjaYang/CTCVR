from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.preview_protocol import preview_source
from src.data.ali_ccp import Sample
from src.data.protocol import (
    assign_split,
    keep_common_in_subset,
    keep_in_subset,
    load_protocol,
    protocol_fingerprint,
    sample_action,
    stable_bucket,
    user_group_key,
)


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs/data_v1.json"
CONFIG_V2_PATH = Path(__file__).resolve().parents[1] / "configs/data_v2.json"


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.config = load_protocol(CONFIG_PATH)

    def test_hash_has_fixed_v1_reference_values(self):
        self.assertEqual(stable_bucket("validation", ["0e71ffdbee24754a"], 20261112, 10000), 9417)
        self.assertEqual(stable_bucket("subset", ["train", "24233"], 20261112, 1000000), 809812)

    def test_hash_is_independent_of_python_hash_seed(self):
        command = [sys.executable, "-c", "from src.data.protocol import stable_bucket; "
                   "print(stable_bucket('validation',['0e71ffdbee24754a'],20261112,10000))"]
        for seed in ["17", "99"]:
            result = subprocess.check_output(command, text=True, env={**os.environ, "PYTHONHASHSEED": seed})
            self.assertEqual(result.strip(), "9417")

    def test_test_source_never_becomes_train_or_validation(self):
        for key in [str(n) for n in range(100)]:
            self.assertEqual(assign_split(key, "test", self.config), "test")

    def test_subset_selection_does_not_use_labels(self):
        decisions = [keep_in_subset(Sample("24233", click, conversion, "key", {}), "train", self.config)
                     for click, conversion in [(0, 0), (0, 1), (1, 0), (1, 1)]]
        self.assertEqual(len(set(decisions)), 1)

    def test_missing_field_is_kept_but_chain_anomaly_is_quarantined(self):
        self.assertEqual(sample_action(Sample("s", 1, 0, "key", {})), "keep")
        self.assertEqual(sample_action(Sample("s", 0, 1, "key", {})), "quarantine")
        with self.assertRaisesRegex(ValueError, "unknown"):
            sample_action(Sample("s", 1, 0, "key", {"unknown": [("id", 1.0)]}))

    def test_unsupported_or_leaking_configuration_is_rejected(self):
        mutations = [
            ("encoding", "fit_on", "all"),
            ("encoding", "reserved_indices", {"PAD": 0, "UNK": 1, "MISSING": 1}),
            ("encoding", "min_frequency", 0),
            ("validation", "validation_buckets", 10000),
            ("subset", "keep_buckets", 1000001),
            ("policies", "invalid_click_conversion", "repair_click"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            for section, key, value in mutations:
                with self.subTest(section=section, key=key):
                    config = deepcopy(self.config)
                    config[section][key] = value
                    path.write_text(json.dumps(config))
                    with self.assertRaises(ValueError):
                        load_protocol(path)

    def test_fingerprint_is_order_independent_and_changes_with_seed(self):
        reordered = dict(reversed(list(self.config.items())))
        self.assertEqual(protocol_fingerprint(self.config), protocol_fingerprint(reordered))
        reordered["seed"] += 1
        self.assertNotEqual(protocol_fingerprint(self.config), protocol_fingerprint(reordered))

    def test_preview_quarantines_and_keeps_groups_together(self):
        self.config["subset"]["keep_buckets"] = self.config["subset"]["bucket_count"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.csv"
            path.write_bytes(b"1,0,0,group_a,0,\n2,1,0,group_a,0,\n3,1,1,group_b,0,\n4,0,1,group_c,0,\n")
            result, groups = preview_source(path, "train", self.config, 100)
        self.assertEqual(result["counts"]["quarantined_before_subset"], 1)
        self.assertEqual(sum(p["rows"] for p in result["partitions"].values()), 3)
        self.assertFalse(groups["train"] & groups["validation"])
        partition = assign_split("group_a", "train", self.config)
        self.assertEqual(result["partitions"][partition]["label_counts"]["0,0"], 1)
        self.assertEqual(result["partitions"][partition]["label_counts"]["1,0"], 1)
        self.assertEqual(result["partitions"]["test"]["rows"], 0)

    def test_preview_fails_on_duplicate_ids_and_parse_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.csv"
            path.write_bytes(b"1,0,0,a,0,\n1,1,0,b,0,\n")
            with self.assertRaisesRegex(ValueError, "duplicate sample_id"):
                preview_source(path, "train", self.config, 100)
            path.write_bytes(b"1,0,0,a,1,\n")
            with self.assertRaisesRegex(ValueError, "samples.csv:1"):
                preview_source(path, "train", self.config, 100)


class ProtocolV2Tests(unittest.TestCase):
    def setUp(self):
        self.config = load_protocol(CONFIG_V2_PATH)

    def test_v2_same_user_consistent_across_train_and_test(self):
        for uid in [str(n) for n in range(200)]:
            in_train = keep_common_in_subset(uid, "common_a", "train", self.config)
            in_test = keep_common_in_subset(uid, "common_b", "test", self.config)
            self.assertEqual(in_train, in_test)

    def test_v2_same_user_stays_in_same_train_or_val_split_across_common_ids(self):
        for uid in [str(n) for n in range(200)]:
            s1 = assign_split("common_1", "train", self.config, user_id=uid)
            s2 = assign_split("common_2", "train", self.config, user_id=uid)
            self.assertEqual(s1, s2)
            self.assertEqual(assign_split("common_1", "test", self.config, user_id=uid), "test")

    def test_v2_missing_user_falls_back_to_namespaced_common_id(self):
        self.assertEqual(
            user_group_key(None, "0e71ffdbee24754a", "train"),
            ["missing_user_common", "train", "0e71ffdbee24754a"],
        )
        self.assertEqual(
            user_group_key("431970", "0e71ffdbee24754a", "train"),
            ["user", "431970"],
        )
        self.assertNotEqual(
            user_group_key(None, "431970", "train"),
            user_group_key("431970", "other", "train"),
        )


if __name__ == "__main__":
    unittest.main()
