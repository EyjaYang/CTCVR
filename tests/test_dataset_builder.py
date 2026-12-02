from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from src.data.dataset_builder import (
    COMMON_FIELDS,
    MISSING_IDX,
    PAD_IDX,
    SAMPLE_FIELDS,
    SampleIdTracker,
    UNK_IDX,
    _compute_line_chunks,
    build_v2_dataset,
    build_vocabularies,
    encode_field_subset,
    extract_user_id_fast,
    fit_train_vocab_and_stats,
    scan_common_table,
)
from src.data.protocol import assign_split, load_protocol

try:
    import pyarrow.parquet as pq
    HAS_PYARROW = True
except ImportError:
    HAS_PYARROW = False

CONFIG_V2_PATH = Path(__file__).resolve().parents[1] / "configs/data_v2.json"


def _make_config(raw_dir: Path, out_dir: Path, keep_buckets: int = 1000) -> dict:
    config = deepcopy(load_protocol(CONFIG_V2_PATH))
    config["raw_data_dir"] = str(raw_dir)
    config["processed_data_dir"] = str(out_dir)
    config["subset"]["keep_buckets"] = keep_buckets
    config["storage"]["rows_per_shard"] = 2
    return config


def _find_users_for_splits(config: dict) -> tuple[str, str]:
    train_uid, val_uid = None, None
    for i in range(1, 5000):
        uid = str(i)
        sp = assign_split("dummy", "train", config, user_id=uid)
        if sp == "train" and train_uid is None:
            train_uid = uid
        elif sp == "validation" and val_uid is None:
            val_uid = uid
        if train_uid and val_uid:
            return train_uid, val_uid
    raise AssertionError("failed to find both train and validation user ids")


def _write_synthetic_raw(raw_dir: Path, train_uid: str, val_uid: str) -> None:
    # common_train: c1 (train_uid, 含 109_14 多值), c2 (val_uid, 含新特征), c3 (无 101 域)
    common_train = (
        f"c1,3,101\x02{train_uid}\x031.0\x01109_14\x02catA\x031.5\x01109_14\x02catB\x030.5\n"
        f"c2,2,101\x02{val_uid}\x031.0\x01109_14\x02catOnlyVal\x032.0\n"
        "c3,1,121\x02p1\x031.0\n"
    ).encode("ascii")
    common_test = (
        f"ct1,2,101\x02{train_uid}\x031.0\x01109_14\x02catA\x031.0\n"
        "ct2,2,101\x029999999\x031.0\x01109_14\x02catOnlyTest\x031.0\n"
    ).encode("ascii")

    # sample_train:
    #   s1, s2 -> c1 (train, catA/catB/itemA 出现 2 次入词表, itemRare 出现 1 次落 UNK)
    #   s3     -> c1 (click=0, conv=1 -> quarantine, 不得参与词表计数!)
    #   s4     -> c2 (validation, itemOnlyVal 出现 2 次但不得入词表!)
    #   s5     -> c2 (validation)
    #   s6     -> c3 (无 101 域)
    sample_train = (
        "1,1,0,c1,2,205\x02itemA\x031.0\x01210\x02intent1\x031.0\n"
        "2,1,1,c1,3,205\x02itemA\x031.0\x01206\x02rareCat\x031.0\x01210\x02intent1\x031.0\n"
        "3,0,1,c1,1,205\x02itemQuarantine\x031.0\n"
        "4,0,0,c2,1,205\x02itemOnlyVal\x031.0\n"
        "5,1,0,c2,1,205\x02itemOnlyVal\x031.0\n"
        "6,0,0,c3,1,205\x02itemA\x031.0\n"
    ).encode("ascii")
    sample_test = (
        "10,1,0,ct1,1,205\x02itemA\x031.0\n"
        "11,0,0,ct2,1,205\x02itemUnseen\x031.0\n"
    ).encode("ascii")

    (raw_dir / "common_features_train.csv").write_bytes(common_train)
    (raw_dir / "common_features_test.csv").write_bytes(common_test)
    (raw_dir / "sample_skeleton_train.csv").write_bytes(sample_train)
    (raw_dir / "sample_skeleton_test.csv").write_bytes(sample_test)


class DatasetBuilderTests(unittest.TestCase):
    def test_extract_user_id_fast_variants(self):
        self.assertIsNone(extract_user_id_fast(b""))
        self.assertIsNone(extract_user_id_fast(b"121\x02100\x031.0\x011101\x02999\x031.0"))
        self.assertEqual(extract_user_id_fast(b"101\x02431970\x031.0\x01121\x0210\x031.0"), "431970")
        self.assertEqual(extract_user_id_fast(b"121\x0210\x031.0\x01101\x02431970\x031.0"), "431970")
        with self.assertRaisesRegex(ValueError, "multiple distinct user_id"):
            extract_user_id_fast(b"101\x021\x031.0\x01101\x022\x031.0")

    def test_vocab_fits_only_on_train_and_encodes_pad_unk_missing_correctly(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp) / "raw"
            out_dir = Path(tmp) / "out"
            raw_dir.mkdir()
            config = _make_config(raw_dir, out_dir, keep_buckets=1000)
            train_uid, val_uid = _find_users_for_splits(config)
            _write_synthetic_raw(raw_dir, train_uid, val_uid)

            all_c, sel_c, _ = scan_common_table(raw_dir / "common_features_train.csv", "train", config)
            vocabs, _, user_stats, fit_stats = fit_train_vocab_and_stats(
                raw_dir / "sample_skeleton_train.csv",
                raw_dir / "common_features_train.csv",
                all_c,
                sel_c,
                config,
            )

            # s3 (0,1) 必须被隔离，不能进入词表
            self.assertEqual(fit_stats["train_source_selected_quarantined"], 1)
            self.assertNotIn("itemQuarantine", vocabs["205"])
            # validation 独有特征绝不能泄漏进词表
            self.assertNotIn("itemOnlyVal", vocabs["205"])
            self.assertNotIn("catOnlyVal", vocabs["109_14"])
            # train 频次 >= 2 的样本侧与公共侧特征进入词表（索引 >= 3）
            self.assertGreaterEqual(vocabs["205"]["itemA"], 3)
            self.assertGreaterEqual(vocabs["109_14"]["catA"], 3)
            self.assertGreaterEqual(vocabs["109_14"]["catB"], 3)
            # train 频次 == 1 的特征落入 UNK
            self.assertNotIn("rareCat", vocabs["206"])
            # train 用户统计正确（s1 点击，s2 点击，s3 隔离不计）
            self.assertEqual(user_stats[train_uid], {"exposures": 2, "clicks": 2})

            # 验证 encode_field_subset 严格区分 UNK=1 与 MISSING=2
            ids_map, vals_map, metrics = encode_field_subset(
                {"205": [("itemA", 1.0), ("unseenItem", 0.5)]},
                ("205", "206"),
                vocabs,
            )
            self.assertEqual(ids_map["205"], [vocabs["205"]["itemA"], UNK_IDX])
            self.assertEqual(vals_map["205"], [1.0, 0.5])
            self.assertEqual(ids_map["206"], [MISSING_IDX])
            self.assertEqual(vals_map["206"], [1.0])
            self.assertEqual(metrics["205"], (0, 1, 2))
            self.assertEqual(metrics["206"], (1, 0, 0))
            self.assertEqual(PAD_IDX, 0)

    def test_missing_common_and_duplicate_keys_fail_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp) / "raw"
            out_dir = Path(tmp) / "out"
            raw_dir.mkdir()
            config = _make_config(raw_dir, out_dir, keep_buckets=1000)

            (raw_dir / "common_features_train.csv").write_bytes(
                b"c1,1,101\x0210\x031.0\nc1,1,101\x0210\x031.0\n"
            )
            with self.assertRaisesRegex(ValueError, "duplicate common_feature_id"):
                scan_common_table(raw_dir / "common_features_train.csv", "train", config)

            (raw_dir / "common_features_train.csv").write_bytes(b"c1,1,101\x0210\x031.0\n")
            (raw_dir / "sample_skeleton_train.csv").write_bytes(b"1,0,0,missing_c,0,\n")
            all_c, sel_c, _ = scan_common_table(raw_dir / "common_features_train.csv", "train", config)
            with self.assertRaisesRegex(ValueError, "missing common_feature_id"):
                fit_train_vocab_and_stats(
                    raw_dir / "sample_skeleton_train.csv",
                    raw_dir / "common_features_train.csv",
                    all_c,
                    sel_c,
                    config,
                )

    @unittest.skipUnless(HAS_PYARROW, "pyarrow not installed in current interpreter")
    def test_end_to_end_parquet_build_and_disjoint_users(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp) / "raw"
            out_dir = Path(tmp) / "out"
            raw_dir.mkdir()
            config = _make_config(raw_dir, out_dir, keep_buckets=1000)
            train_uid, val_uid = _find_users_for_splits(config)
            _write_synthetic_raw(raw_dir, train_uid, val_uid)

            meta = build_v2_dataset(config, output_dir=out_dir, verbose=False)
            self.assertEqual(meta["user_overlap"]["train_val_user_overlap"], 0)
            self.assertEqual(meta["user_overlap"]["train_test_user_overlap"], 1)
            self.assertEqual(meta["sources"]["train"]["selected_quarantined"], 1)

            common_train_tbl = pq.read_table(out_dir / "common/train.parquet")
            self.assertEqual(common_train_tbl.num_rows, 3)
            self.assertEqual(common_train_tbl["common_idx"].to_pylist(), [0, 1, 2])
            for fid in COMMON_FIELDS:
                self.assertIn(f"f_{fid}_ids", common_train_tbl.column_names)

            test_tbl = pq.read_table(out_dir / "samples/test/part-00000.parquet")
            self.assertEqual(test_tbl.num_rows, 2)
            for fid in SAMPLE_FIELDS:
                self.assertIn(f"f_{fid}_ids", test_tbl.column_names)
            # test 第 2 条商品是未见过的 itemUnseen -> UNK=1
            self.assertEqual(test_tbl["f_205_ids"].to_pylist()[1], [UNK_IDX])

            # 校验 quarantine.jsonl 内容
            q_lines = (out_dir / "quarantine.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(q_lines), 1)
            self.assertEqual(json.loads(q_lines[0])["sample_id"], "3")

    def test_sample_id_tracker_merge_and_line_chunks(self):
        t1, t2 = SampleIdTracker(initial_capacity=64), SampleIdTracker(initial_capacity=64)
        t1.add_or_raise("10", "a")
        t1.add_or_raise("abc", "a")
        t2.add_or_raise("11", "b")
        t1.merge_or_raise(t2, "merge")
        t3 = SampleIdTracker(initial_capacity=64)
        t3.add_or_raise("10", "c")
        with self.assertRaisesRegex(ValueError, "duplicate sample_id=10"):
            t1.merge_or_raise(t3, "merge")

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "lines.txt"
            lines = [f"row_{i:04d}\n".encode("ascii") for i in range(50)]
            p.write_bytes(b"".join(lines))
            chunks = _compute_line_chunks(p, 4)
            reconstructed = []
            with p.open("rb") as f:
                for s, e in chunks:
                    f.seek(s)
                    while f.tell() < e:
                        reconstructed.append(f.readline())
            self.assertEqual(reconstructed, lines)


if __name__ == "__main__":
    unittest.main()
