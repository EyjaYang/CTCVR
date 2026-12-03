from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from src.data.ali_ccp import FIELD_IDS
from src.data.dataset_builder import build_v2_dataset
from src.data.protocol import assign_split, load_protocol

try:
    import pyarrow  # noqa: F401
    import torch
    from src.data.dataloader import AliCCPBatchLoader, CommonFeatureStore, load_vocab_sizes
    HAS_TORCH_ARROW = True
except ImportError:
    HAS_TORCH_ARROW = False

CONFIG_V2_PATH = Path(__file__).resolve().parents[1] / "configs/data_v2.json"
REAL_V2_DIR = Path(__file__).resolve().parents[1] / "data/processed/aliccp_v2_user10pct"


def _make_synthetic_dataset(root: Path) -> Path:
    raw_dir = root / "raw"
    out_dir = root / "processed"
    raw_dir.mkdir()
    config = deepcopy(load_protocol(CONFIG_V2_PATH))
    config["raw_data_dir"] = str(raw_dir)
    config["processed_data_dir"] = str(out_dir)
    config["subset"]["keep_buckets"] = 1000
    config["storage"]["rows_per_shard"] = 2

    train_uid, val_uid = None, None
    for i in range(1, 5000):
        sp = assign_split("c", "train", config, user_id=str(i))
        if sp == "train" and train_uid is None:
            train_uid = str(i)
        elif sp == "validation" and val_uid is None:
            val_uid = str(i)
        if train_uid and val_uid:
            break

    (raw_dir / "common_features_train.csv").write_bytes(
        (
            f"c1,3,101\x02{train_uid}\x031.0\x01109_14\x02catA\x031.5\x01109_14\x02catB\x030.5\n"
            f"c2,2,101\x02{val_uid}\x031.0\x01109_14\x02catA\x032.0\n"
        ).encode("ascii")
    )
    (raw_dir / "common_features_test.csv").write_bytes(
        f"ct1,2,101\x02{train_uid}\x031.0\x01109_14\x02catA\x031.0\n".encode("ascii")
    )
    (raw_dir / "sample_skeleton_train.csv").write_bytes(
        (
            "1,1,0,c1,2,205\x02iA\x031.0\x01210\x02p1\x031.0\n"
            "2,0,0,c1,3,205\x02iA\x031.0\x01210\x02p1\x031.0\x01210\x02p2\x030.5\n"
            "3,0,0,c1,1,205\x02iA\x031.0\n"
            "4,1,1,c2,1,205\x02iA\x031.0\n"
        ).encode("ascii")
    )
    (raw_dir / "sample_skeleton_test.csv").write_bytes(
        "10,0,0,ct1,1,205\x02iA\x031.0\n".encode("ascii")
    )
    build_v2_dataset(config, output_dir=out_dir, workers=1, verbose=False)
    return out_dir


@unittest.skipUnless(HAS_TORCH_ARROW, "torch and pyarrow required")
class DataLoaderTests(unittest.TestCase):
    def test_synthetic_decoupled_loading_pad_mask_and_neg_sampling_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = _make_synthetic_dataset(Path(tmp))
            vocab_sizes = load_vocab_sizes(out_dir)
            self.assertEqual(set(vocab_sizes.keys()), set(FIELD_IDS))

            # 验证/测试集严禁负采样
            with self.assertRaisesRegex(ValueError, "forbidden"):
                AliCCPBatchLoader(out_dir, split="validation", neg_sample_rate=0.5)
            with self.assertRaisesRegex(ValueError, "forbidden"):
                AliCCPBatchLoader(out_dir, split="test", neg_sample_rate=0.5)

            loader = AliCCPBatchLoader(out_dir, split="train", batch_size=2, shuffle=False, include_user_id=True)
            batches = list(loader)
            self.assertEqual(len(batches), 2)  # 3 train rows -> batch(2) + batch(1)
            b0 = batches[0]
            self.assertEqual(b0["click"].shape, (2,))
            self.assertEqual(set(b0["fields"].keys()), set(FIELD_IDS))

            # 样本 1 的 210 域长度为 1，样本 2 的 210 域长度为 2 -> 对齐为 [2, 2] 且 PAD 位为 0 / mask=False
            ids_210, vals_210, mask_210 = b0["fields"]["210"]
            self.assertEqual(ids_210.shape, (2, 2))
            self.assertEqual(ids_210[0, 1].item(), 0)
            self.assertEqual(vals_210[0, 1].item(), 0.0)
            self.assertFalse(mask_210[0, 1].item())
            self.assertTrue(mask_210[1, 1].item())

            # 样本 3 缺 210 域 -> MISSING=2
            b1 = batches[1]
            ids_210_b1, vals_210_b1, mask_210_b1 = b1["fields"]["210"]
            self.assertEqual(ids_210_b1.tolist(), [[2]])
            self.assertEqual(vals_210_b1.tolist(), [[1.0]])
            self.assertTrue(mask_210_b1[0, 0].item())

            # train 与 validation 可共享同一个 CommonFeatureStore
            shared_common = CommonFeatureStore(out_dir / "common/train.parquet")
            val_loader = AliCCPBatchLoader(
                out_dir, split="validation", batch_size=4, common_store=shared_common, include_user_id=True
            )
            val_batches = list(val_loader)
            self.assertEqual(len(val_batches), 1)
            self.assertEqual(val_batches[0]["conversion"].tolist(), [1.0])

    @unittest.skipUnless(REAL_V2_DIR.exists(), "real aliccp_v2_user10pct dataset not built yet")
    def test_real_v2_first_batch_sanity(self):
        vocab_sizes = load_vocab_sizes(REAL_V2_DIR)
        loader = AliCCPBatchLoader(
            REAL_V2_DIR,
            split="validation",
            batch_size=512,
            shuffle=False,
            max_len_per_field={"150_14": 64},
            include_user_id=True,
        )
        first_batch = next(iter(loader))
        self.assertEqual(first_batch["click"].shape, (512,))
        self.assertEqual(len(first_batch["user_id_raw"]), 512)
        for fid in FIELD_IDS:
            ids, vals, mask = first_batch["fields"][fid]
            self.assertEqual(ids.shape[0], 512)
            self.assertEqual(ids.shape, vals.shape)
            self.assertEqual(ids.shape, mask.shape)
            self.assertGreaterEqual(int(ids.min().item()), 0)
            self.assertLess(int(ids.max().item()), vocab_sizes[fid])
            # 所有 PAD 位置必须 ids==0 且 vals==0.0
            pad_pos = ~mask
            if pad_pos.any():
                self.assertTrue(torch.all(ids[pad_pos] == 0).item())
                self.assertTrue(torch.all(vals[pad_pos] == 0.0).item())
        self.assertLessEqual(first_batch["fields"]["150_14"][0].shape[1], 64)


if __name__ == "__main__":
    unittest.main()
