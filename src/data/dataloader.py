"""Ali-CCP v2 解耦分片 Parquet 高速 PyTorch 数据加载器。

核心工程设计：
1. 公共表 common/{train,test}.parquet 全量常驻内存为紧凑 CSR 数组（offsets + flat ids/vals），
   通过样本表的整数下标 common_idx 实现 O(1) 零哈希拼接；
2. 利用 PyArrow list 数组的底层 offsets 缓冲区直接零循环向量化组装 [B, L] 变长张量，
   严格保证 PAD=0 处 ids=0、vals=0.0、mask=False；
3. 内置负采样协议红线：仅允许对 split=='train' 按保留概率 r 下采样 click=0 负样本，
   对 validation/test 传入 neg_sample_rate < 1.0 直接抛异常拦截。
"""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterator

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from src.data.ali_ccp import FIELD_IDS
from src.data.dataset_builder import COMMON_FIELDS, SAMPLE_FIELDS


@dataclass(frozen=True)
class CSRField:
    """紧凑 CSR 表示单列变长稀疏特征，避免百万级 Python 嵌套 list 内存与 GC 开销。"""

    offsets: np.ndarray  # int64[N + 1]
    ids: np.ndarray      # int32[total_nnz]
    vals: np.ndarray     # float32[total_nnz]
    is_fixed_single: bool

    @classmethod
    def from_arrow(cls, ids_col: pa.ChunkedArray, vals_col: pa.ChunkedArray) -> "CSRField":
        ids_arr = ids_col.combine_chunks()
        vals_arr = vals_col.combine_chunks()
        offsets = ids_arr.offsets.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        flat_ids = ids_arr.values.to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
        flat_vals = vals_arr.values.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        lengths = offsets[1:] - offsets[:-1]
        is_fixed_single = bool(len(lengths) > 0 and np.all(lengths == 1))
        return cls(offsets=offsets, ids=flat_ids, vals=flat_vals, is_fixed_single=is_fixed_single)

    def gather_batch(
        self,
        row_idx: np.ndarray,
        max_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """纯 NumPy 向量化组装 [B, L] 批次张量（PAD=0 处 vals=0.0, mask=False）。"""
        bsz = len(row_idx)
        if bsz == 0:
            return (
                torch.empty((0, 1), dtype=torch.long),
                torch.empty((0, 1), dtype=torch.float32),
                torch.empty((0, 1), dtype=torch.bool),
            )
        if self.is_fixed_single:
            starts = self.offsets[row_idx]
            out_ids = self.ids[starts].astype(np.int64)[:, None]
            out_vals = self.vals[starts][:, None]
            out_mask = np.ones((bsz, 1), dtype=np.bool_)
            return (
                torch.from_numpy(out_ids),
                torch.from_numpy(out_vals.copy()),
                torch.from_numpy(out_mask),
            )

        starts = self.offsets[row_idx]
        lengths = self.offsets[row_idx + 1] - starts
        if max_len is not None:
            lengths = np.minimum(lengths, max_len)
        max_l = max(1, int(lengths.max()))

        pos = np.arange(max_l, dtype=np.int64)[None, :]
        valid = pos < lengths[:, None]
        if len(self.ids) == 0:
            out_ids = np.zeros((bsz, max_l), dtype=np.int64)
            out_vals = np.zeros((bsz, max_l), dtype=np.float32)
        else:
            gather_idx = np.where(valid, starts[:, None] + pos, 0)
            out_ids = np.where(valid, self.ids[gather_idx], 0).astype(np.int64)
            out_vals = np.where(valid, self.vals[gather_idx], 0.0).astype(np.float32)
        return (
            torch.from_numpy(out_ids),
            torch.from_numpy(out_vals),
            torch.from_numpy(valid),
        )


class CommonFeatureStore:
    """常驻内存的解耦公共特征表（train/validation 共用 common/train.parquet，test 用 common/test.parquet）。"""

    def __init__(self, parquet_path: Path):
        table = pq.read_table(parquet_path)
        common_idx = table["common_idx"].to_numpy(zero_copy_only=False)
        if not np.array_equal(common_idx, np.arange(len(common_idx), dtype=common_idx.dtype)):
            raise ValueError(f"{parquet_path}: common_idx must be contiguous 0..M-1")
        self.num_rows = len(common_idx)
        self.user_ids_raw: list[str | None] = table["user_id_raw"].to_pylist()
        self.fields: dict[str, CSRField] = {
            fid: CSRField.from_arrow(table[f"f_{fid}_ids"], table[f"f_{fid}_vals"])
            for fid in COMMON_FIELDS
        }


def load_vocab_sizes(processed_dir: Path) -> dict[str, int]:
    """从 vocab.json 读取 23 个特征域的词表大小（仅加载元数据头，避免大字典反复解析）。"""
    meta_path = processed_dir / "metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return {fid: int(meta["vocab_stats"][fid]["vocab_size"]) for fid in FIELD_IDS}
    vocab = json.loads((processed_dir / "vocab.json").read_text(encoding="utf-8"))
    return {fid: int(vocab["vocab_sizes"][fid]) for fid in FIELD_IDS}


class AliCCPBatchLoader:
    """面向 Ali-CCP v2 解耦分片 Parquet 的高速批次迭代器。

    Args:
        processed_dir: 预处理产物目录（如 data/processed/aliccp_v2_user10pct）。
        split: 'train' | 'validation' | 'test'。
        batch_size: 批次大小（如 4096）。
        shuffle: 是否在每轮打乱分片顺序与分片内样本顺序（验证/测试默认 False）。
        seed: 确定性随机种子；每调用 set_epoch(epoch) 会确定性派生新一轮种子。
        neg_sample_rate: 仅 train 允许 < 1.0，对未点击负样本（click==0）按保留概率 r 独立下采样。
        max_len_per_field: 可选字典，对超长多值域（如 150_14）按前缀截断长度。
        include_user_id: 是否在 batch 中附带原始 user_id_raw 列表（评估 GAUC / 分群时开启）。
        common_store: 可传入已加载的 CommonFeatureStore，避免 train 与 validation 重复读取 common/train.parquet。
    """

    def __init__(
        self,
        processed_dir: Path,
        split: str,
        batch_size: int = 4096,
        shuffle: bool = False,
        seed: int = 2026,
        neg_sample_rate: float = 1.0,
        max_len_per_field: dict[str, int] | None = None,
        include_user_id: bool = False,
        common_store: CommonFeatureStore | None = None,
        global_shuffle: bool = False,
    ):
        if split not in ("train", "validation", "test"):
            raise ValueError(f"unsupported split={split!r}")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not (0.0 < neg_sample_rate <= 1.0):
            raise ValueError("neg_sample_rate must be in (0, 1]")
        if split != "train" and neg_sample_rate < 1.0:
            raise ValueError("negative sampling is strictly forbidden on validation/test splits")

        self.processed_dir = Path(processed_dir)
        self.split = split
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.global_shuffle = global_shuffle
        self.seed = seed
        self.epoch = 0
        self.neg_sample_rate = neg_sample_rate
        self.max_len_per_field = dict(max_len_per_field or {})
        self.include_user_id = include_user_id

        common_name = "test.parquet" if split == "test" else "train.parquet"
        self.common_store = common_store or CommonFeatureStore(self.processed_dir / "common" / common_name)
        self.shard_paths = sorted((self.processed_dir / "samples" / split).glob("part-*.parquet"))
        if not self.shard_paths:
            raise FileNotFoundError(f"no sample Parquet shards found under {self.processed_dir / 'samples' / split}")

        self._cached_all: tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, CSRField]] | None = None
        if self.global_shuffle:
            full_table = pq.read_table(self.shard_paths)
            self._cached_all = (
                full_table["click"].to_numpy(zero_copy_only=False).astype(np.float32, copy=False),
                full_table["conversion"].to_numpy(zero_copy_only=False).astype(np.float32, copy=False),
                full_table["common_idx"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False),
                {
                    fid: CSRField.from_arrow(full_table[f"f_{fid}_ids"], full_table[f"f_{fid}_vals"])
                    for fid in SAMPLE_FIELDS
                },
            )

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _iter_table(
        self,
        click: np.ndarray,
        conversion: np.ndarray,
        common_idx: np.ndarray,
        sample_fields: dict[str, CSRField],
        rng: np.random.Generator,
    ) -> Iterator[dict]:
        n_rows = len(click)
        if n_rows == 0:
            return
        if self.neg_sample_rate < 1.0:
            # 仅对未点击负样本按比例 r 独立保留；正样本（click==1）100% 保留
            keep_mask = (click > 0.5) | (rng.random(n_rows) < self.neg_sample_rate)
            indices = np.nonzero(keep_mask)[0]
        else:
            indices = np.arange(n_rows, dtype=np.int64)

        if self.shuffle and len(indices) > 1:
            rng.shuffle(indices)

        for start in range(0, len(indices), self.batch_size):
            b_idx = indices[start : start + self.batch_size]
            c_idx = common_idx[b_idx]

            fields_batch: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
            for fid in COMMON_FIELDS:
                fields_batch[fid] = self.common_store.fields[fid].gather_batch(
                    c_idx, max_len=self.max_len_per_field.get(fid)
                )
            for fid in SAMPLE_FIELDS:
                fields_batch[fid] = sample_fields[fid].gather_batch(
                    b_idx, max_len=self.max_len_per_field.get(fid)
                )

            batch = {
                "click": torch.from_numpy(click[b_idx].copy()),
                "conversion": torch.from_numpy(conversion[b_idx].copy()),
                "fields": fields_batch,
            }
            if self.include_user_id:
                batch["user_id_raw"] = [self.common_store.user_ids_raw[i] for i in c_idx.tolist()]
            yield batch

    def __iter__(self) -> Iterator[dict]:
        rng = np.random.default_rng(self.seed + self.epoch)
        if self._cached_all is not None:
            click, conversion, common_idx, sample_fields = self._cached_all
            yield from self._iter_table(click, conversion, common_idx, sample_fields, rng)
            return

        shards = list(self.shard_paths)
        if self.shuffle:
            rng.shuffle(shards)

        for shard_path in shards:
            table = pq.read_table(shard_path)
            if table.num_rows == 0:
                continue
            click = table["click"].to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
            conversion = table["conversion"].to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
            common_idx = table["common_idx"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            sample_fields = {
                fid: CSRField.from_arrow(table[f"f_{fid}_ids"], table[f"f_{fid}_vals"])
                for fid in SAMPLE_FIELDS
            }
            yield from self._iter_table(click, conversion, common_idx, sample_fields, rng)
