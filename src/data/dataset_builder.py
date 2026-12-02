"""Ali-CCP v2 数据预处理核心：按用户 101 抽样、防泄漏训练词表拟合与解耦 Parquet 落盘。

性能优化说明：
- Pass 1 公共表扫描仅校验主键唯一与轻量提取 101，不重复解析全部特征；
- 公共表与样本表均支持按换行对齐字节块多进程并行校验/词表统计/编码，结果与单进程 100% 等价；
- 公共特征词表频次通过 train 曝光引用计数一次性汇总，避免逐曝光展开公共特征。
"""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import time
from typing import Iterable
from zoneinfo import ZoneInfo

from src.data.ali_ccp import FIELD_IDS, Features, parse_common, parse_sample
from src.data.protocol import assign_split, keep_common_in_subset, protocol_fingerprint, sample_action

COMMON_FIELDS = (
    "101", "109_14", "110_14", "121", "122", "124", "125",
    "126", "127", "127_14", "128", "129", "150_14",
)
SAMPLE_FIELDS = (
    "205", "206", "207", "210", "216", "301", "508", "509", "702", "853",
)
COMMON_FIELD_SET = frozenset(COMMON_FIELDS)
SAMPLE_FIELD_SET = frozenset(SAMPLE_FIELDS)
assert COMMON_FIELD_SET | SAMPLE_FIELD_SET == frozenset(FIELD_IDS)
assert COMMON_FIELD_SET.isdisjoint(SAMPLE_FIELD_SET)

PAD_IDX = 0
UNK_IDX = 1
MISSING_IDX = 2


@dataclass(frozen=True)
class SelectedCommonMeta:
    common_idx: int
    common_id: str
    split: str
    user_id: str | None
    row_number: int
    byte_offset: int


class SampleIdTracker:
    """低内存 sample_id 去重校验：正整数用紧凑 bitset，其余回退到 set。"""

    def __init__(self, initial_capacity: int = 1_000_000):
        self._bits = bytearray((initial_capacity >> 3) + 1)
        self._other: set[str] = set()

    def add_or_raise(self, sample_id: str, context: str) -> None:
        if sample_id.isascii() and sample_id.isdigit():
            value = int(sample_id)
            if 0 <= value <= 200_000_000:
                byte_idx = value >> 3
                if byte_idx >= len(self._bits):
                    new_len = max(byte_idx + 1, len(self._bits) * 2)
                    self._bits.extend(bytearray(new_len - len(self._bits)))
                mask = 1 << (value & 7)
                if self._bits[byte_idx] & mask:
                    raise ValueError(f"{context}: duplicate sample_id={sample_id}")
                self._bits[byte_idx] |= mask
                return
        if sample_id in self._other:
            raise ValueError(f"{context}: duplicate sample_id={sample_id}")
        self._other.add(sample_id)

    def merge_or_raise(self, other: "SampleIdTracker", context: str) -> None:
        if len(other._bits) > len(self._bits):
            self._bits.extend(bytearray(len(other._bits) - len(self._bits)))
        for idx, b in enumerate(other._bits):
            if b:
                if self._bits[idx] & b:
                    conflict_bit = (self._bits[idx] & b)
                    bit_pos = (conflict_bit & -conflict_bit).bit_length() - 1
                    raise ValueError(f"{context}: duplicate sample_id={(idx << 3) + bit_pos}")
                self._bits[idx] |= b
        overlap = self._other & other._other
        if overlap:
            raise ValueError(f"{context}: duplicate sample_id={next(iter(overlap))}")
        self._other.update(other._other)


def extract_user_id_fast(blob: bytes) -> str | None:
    """从公共行 feature_list 字节串快速提取 101 域用户 ID，不解析整行其余数百条目。"""
    if not blob:
        return None
    found: str | None = None
    pos = 0
    blob_len = len(blob)
    while pos < blob_len:
        if pos == 0 and blob.startswith(b"101\x02"):
            start = 4
        else:
            idx = blob.find(b"\x01101\x02", pos)
            if idx == -1:
                break
            start = idx + 5
        sep3 = blob.find(b"\x03", start)
        if sep3 == -1:
            raise ValueError("malformed 101 feature entry: missing \\x03 delimiter")
        fid_bytes = blob[start:sep3]
        if not fid_bytes or not fid_bytes.isascii():
            raise ValueError("invalid feature_id in 101 field")
        fid = fid_bytes.decode("ascii")
        if found is not None and found != fid:
            raise ValueError(f"multiple distinct user_id values in 101 field: {found!r}, {fid!r}")
        found = fid
        next_entry = blob.find(b"\x01", sep3 + 1)
        if next_entry == -1:
            break
        pos = next_entry
    return found


def _extract_user_id_from_parsed(features: Features) -> str | None:
    items = features.get("101")
    if not items:
        return None
    unique_ids = {fid for fid, _ in items}
    if len(unique_ids) > 1:
        raise ValueError(f"multiple distinct user_id values in 101 field: {sorted(unique_ids)}")
    return next(iter(unique_ids))


def _compute_line_chunks(path: Path, num_chunks: int) -> list[tuple[int, int]]:
    """按字节大小将文件划分为换行对齐的 [start, end) 区间。"""
    file_size = path.stat().st_size
    if file_size == 0 or num_chunks <= 1:
        return [(0, file_size)]
    raw_step = max(1, file_size // num_chunks)
    bounds = [0]
    with path.open("rb") as stream:
        for i in range(1, num_chunks):
            target = i * raw_step
            if target <= bounds[-1]:
                continue
            if target >= file_size:
                break
            stream.seek(target)
            stream.readline()  # 推进到下一行起始位置
            pos = stream.tell()
            if pos > bounds[-1] and pos < file_size:
                bounds.append(pos)
    bounds.append(file_size)
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1) if bounds[i] < bounds[i + 1]]


def _scan_common_chunk(args: tuple[str, int, int, str, dict]):
    """并行扫描公共表的一个字节块：提取全部 common_id 及 10% 入选记录偏移（不做完整特征解析）。"""
    path_str, start, end, source_split, config = args
    path = Path(path_str)
    chunk_all_ids: list[str] = []
    seen_local: set[str] = set()
    selected_rows: list[tuple[str, str, str | None, int]] = []  # (common_id, split, user_id, offset)
    row_count = 0

    with path.open("rb") as stream:
        stream.seek(start)
        offset = start
        while offset < end:
            line = stream.readline()
            if not line:
                break
            line_len = len(line)
            row_count += 1
            stripped = line.rstrip(b"\r\n")
            parts = stripped.split(b",", 2)
            if len(parts) != 3 or not parts[0] or not parts[0].isascii():
                raise ValueError(f"{path.name}:byte@{offset}: invalid common row structure")
            common_id = parts[0].decode("ascii")
            if common_id in seen_local:
                raise ValueError(f"{path.name}:byte@{offset}: duplicate common_feature_id={common_id!r}")
            seen_local.add(common_id)
            chunk_all_ids.append(common_id)

            try:
                fast_uid = extract_user_id_fast(parts[2])
            except ValueError as error:
                raise ValueError(f"{path.name}:byte@{offset}: {error}") from error

            if keep_common_in_subset(fast_uid, common_id, source_split, config):
                split = assign_split(common_id, source_split, config, user_id=fast_uid)
                selected_rows.append((common_id, split, fast_uid, offset))
            offset += line_len

    return row_count, chunk_all_ids, selected_rows


def scan_common_table(
    common_path: Path,
    source_split: str,
    config: dict,
    workers: int = 1,
    verbose: bool = False,
) -> tuple[set[str], dict[str, SelectedCommonMeta], dict]:
    """全量扫描单个公共表：校验主键唯一，按 v2 协议选出 10% 用户公共记录并记录字节偏移。"""
    t0 = time.monotonic()
    file_size = common_path.stat().st_size
    if file_size == 0:
        raise ValueError(f"{common_path.name}: empty common table")

    effective_workers = workers if (workers > 1 and file_size >= 4 * 1024 * 1024) else 1
    chunks = _compute_line_chunks(common_path, effective_workers)
    tasks = [(str(common_path), s, e, source_split, config) for s, e in chunks]

    if len(tasks) == 1:
        chunk_results = [_scan_common_chunk(tasks[0])]
    else:
        with ProcessPoolExecutor(max_workers=effective_workers) as pool:
            chunk_results = list(pool.map(_scan_common_chunk, tasks))

    all_common_ids: set[str] = set()
    selected: dict[str, SelectedCommonMeta] = {}
    stats = {
        "total_common_rows": 0,
        "selected_common_rows": 0,
        "selected_missing_user_common_rows": 0,
        "selected_by_split": Counter(),
        "selected_unique_users": set(),
    }

    row_base = 0
    next_common_idx = 0
    for chunk_rows, chunk_all_ids, selected_rows in chunk_results:
        for local_i, cid in enumerate(chunk_all_ids, 1):
            if cid in all_common_ids:
                raise ValueError(f"{common_path.name}:{row_base + local_i}: duplicate common_feature_id={cid!r}")
            all_common_ids.add(cid)
        for cid, split, uid, offset in selected_rows:
            selected[cid] = SelectedCommonMeta(
                common_idx=next_common_idx,
                common_id=cid,
                split=split,
                user_id=uid,
                row_number=row_base + 1,  # 精确校验与读取以 byte_offset 为准
                byte_offset=offset,
            )
            next_common_idx += 1
            stats["selected_common_rows"] += 1
            stats["selected_by_split"][split] += 1
            if uid is None:
                stats["selected_missing_user_common_rows"] += 1
            else:
                stats["selected_unique_users"].add(uid)
        row_base += chunk_rows

    stats["total_common_rows"] = row_base
    if verbose:
        dt = time.monotonic() - t0
        print(
            f"  [{source_split}] common scanned: {row_base:,} rows, selected {stats['selected_common_rows']:,} "
            f"in {dt:.1f}s ({effective_workers} workers)",
            flush=True,
        )
    return all_common_ids, selected, stats


def build_vocabularies(
    vocab_counts: dict[str, Counter[str]],
    min_frequency: int,
) -> tuple[dict[str, dict[str, int]], dict[str, dict[str, int]]]:
    """根据最终 train 统计构建分域确定性词表：0=PAD, 1=UNK, 2=MISSING, 3+ 按频次降序。"""
    vocabs: dict[str, dict[str, int]] = {}
    vocab_stats: dict[str, dict[str, int]] = {}
    for field_id in FIELD_IDS:
        counter = vocab_counts[field_id]
        kept = sorted(
            ((fid, freq) for fid, freq in counter.items() if freq >= min_frequency),
            key=lambda item: (-item[1], item[0]),
        )
        vocabs[field_id] = {fid: idx for idx, (fid, _) in enumerate(kept, start=3)}
        vocab_stats[field_id] = {
            "train_unique_raw": len(counter),
            "kept_ids": len(kept),
            "dropped_low_freq_ids": len(counter) - len(kept),
            "vocab_size": 3 + len(kept),
        }
    return vocabs, vocab_stats


def encode_field_subset(
    features: Features,
    field_ids: Iterable[str],
    vocabs: dict[str, dict[str, int]],
) -> tuple[dict[str, list[int]], dict[str, list[float]], dict[str, tuple[int, int, int]]]:
    """将指定域集合编码为整数 ID 列表与浮点权重列表。"""
    ids_map: dict[str, list[int]] = {}
    vals_map: dict[str, list[float]] = {}
    metrics: dict[str, tuple[int, int, int]] = {}
    for field_id in field_ids:
        items = features.get(field_id)
        if not items:
            ids_map[field_id] = [MISSING_IDX]
            vals_map[field_id] = [1.0]
            metrics[field_id] = (1, 0, 0)
        else:
            vocab = vocabs[field_id]
            encoded_ids: list[int] = []
            encoded_vals: list[float] = []
            unk_count = 0
            for fid, val in items:
                idx = vocab.get(fid, UNK_IDX)
                if idx == UNK_IDX:
                    unk_count += 1
                encoded_ids.append(idx)
                encoded_vals.append(float(val))
            ids_map[field_id] = encoded_ids
            vals_map[field_id] = encoded_vals
            metrics[field_id] = (0, unk_count, len(items))
    return ids_map, vals_map, metrics


def _parse_sample_prefix(line: bytes, context: str) -> tuple[str, int, int, str]:
    """轻量解析样本行前 4 列用于快速过滤未入选样本，同时强制校验标签与主键格式。"""
    stripped = line.rstrip(b"\r\n")
    parts = stripped.split(b",", 5)
    if len(parts) != 6:
        raise ValueError(f"{context}: expected 6 columns, got {len(parts)}")
    sample_id_b, click_b, conv_b, common_id_b = parts[0], parts[1], parts[2], parts[3]
    if not sample_id_b or not common_id_b or not sample_id_b.isascii() or not common_id_b.isascii():
        raise ValueError(f"{context}: empty or non-ascii sample_id/common_feature_id")
    if click_b not in (b"0", b"1") or conv_b not in (b"0", b"1"):
        raise ValueError(f"{context}: click and conversion must be binary labels")
    return (
        sample_id_b.decode("ascii"),
        1 if click_b == b"1" else 0,
        1 if conv_b == b"1" else 0,
        common_id_b.decode("ascii"),
    )


def _fit_sample_chunk(args: tuple[str, int, int, set[str], dict[str, tuple[str, str | None]], int | None]):
    """并行扫描 sample_skeleton_train 的一个字节块，统计样本侧词表与公共键引用次数。"""
    path_str, start, end, all_common_ids, selected_light, max_samples = args
    path = Path(path_str)
    vocab_counts: dict[str, Counter[str]] = {fid: Counter() for fid in SAMPLE_FIELDS}
    common_train_ref_count: Counter[str] = Counter()
    user_train_stats: dict[str, list[int]] = {}  # uid -> [exposures, clicks]
    tracker = SampleIdTracker(initial_capacity=256_000)
    stats = Counter()

    with path.open("rb") as stream:
        stream.seek(start)
        offset = start
        local_row = 0
        while offset < end:
            if max_samples is not None and local_row >= max_samples:
                break
            line = stream.readline()
            if not line:
                break
            offset += len(line)
            local_row += 1
            context = f"{path.name}:byte@{offset - len(line)}"
            sample_id, click, conversion, common_id = _parse_sample_prefix(line, context)
            tracker.add_or_raise(sample_id, context)
            if common_id not in all_common_ids:
                raise ValueError(f"{context}: missing common_feature_id={common_id!r}")
            stats["train_source_scanned"] += 1
            if click == 0 and conversion == 1:
                stats["train_source_raw_quarantined_all"] += 1

            sel = selected_light.get(common_id)
            if sel is None:
                stats["train_source_not_selected"] += 1
                continue

            try:
                sample = parse_sample(line)
                action = sample_action(sample)
                unexpected_side = set(sample.features) - SAMPLE_FIELD_SET
                if unexpected_side:
                    raise ValueError(f"unexpected common-side fields in sample table: {sorted(unexpected_side)}")
            except ValueError as error:
                raise ValueError(f"{context}: {error}") from error

            if action == "quarantine":
                stats["train_source_selected_quarantined"] += 1
                continue

            split, user_id = sel
            if split == "train":
                stats["train_fit_rows"] += 1
                common_train_ref_count[common_id] += 1
                if user_id is not None:
                    rec = user_train_stats.get(user_id)
                    if rec is None:
                        user_train_stats[user_id] = [1, click]
                    else:
                        rec[0] += 1
                        rec[1] += click
                for field_id, items in sample.features.items():
                    for fid in {entry_fid for entry_fid, _ in items}:
                        vocab_counts[field_id][fid] += 1
            else:
                stats["val_rows_seen"] += 1

    return vocab_counts, common_train_ref_count, user_train_stats, tracker, stats


def _fit_common_vocab_batch(args: tuple[str, list[tuple[str, str | None, int, int]]]):
    """并行解析一组被 train 曝光引用的公共行，校验格式并按引用次数汇总公共侧词表频次。"""
    common_path_str, batch = args
    common_path = Path(common_path_str)
    vocab_counts: dict[str, Counter[str]] = {fid: Counter() for fid in COMMON_FIELDS}
    with common_path.open("rb") as stream:
        for expected_cid, expected_uid, byte_offset, ref_cnt in batch:
            stream.seek(byte_offset)
            line = stream.readline()
            try:
                common = parse_common(line)
                if common.common_id != expected_cid:
                    raise ValueError(f"expected common_id={expected_cid!r}, got {common.common_id!r}")
                unknown = set(common.features) - set(FIELD_IDS)
                if unknown:
                    raise ValueError(f"unknown feature fields: {sorted(unknown)}")
                unexpected_side = set(common.features) - COMMON_FIELD_SET
                if unexpected_side:
                    raise ValueError(f"unexpected sample-side fields in common table: {sorted(unexpected_side)}")
                parsed_uid = _extract_user_id_from_parsed(common.features)
                if parsed_uid != expected_uid:
                    raise ValueError(f"fast user_id mismatch: fast={expected_uid!r}, parsed={parsed_uid!r}")
            except ValueError as error:
                raise ValueError(f"{common_path.name}:byte@{byte_offset}: {error}") from error
            for field_id, items in common.features.items():
                for fid in {entry_fid for entry_fid, _ in items}:
                    vocab_counts[field_id][fid] += ref_cnt
    return vocab_counts


def fit_train_vocab_and_stats(
    sample_train_path: Path,
    common_train_path: Path,
    all_train_common_ids: set[str],
    selected_train_common: dict[str, SelectedCommonMeta],
    config: dict,
    max_samples: int | None = None,
    workers: int = 1,
    verbose: bool = False,
) -> tuple[dict[str, dict[str, int]], dict[str, dict[str, int]], dict[str, dict[str, int]], dict]:
    """Pass 2a：仅在最终 train 分区拟合词表，统计训练集用户活跃度。"""
    t0 = time.monotonic()
    selected_light = {cid: (meta.split, meta.user_id) for cid, meta in selected_train_common.items()}
    file_size = sample_train_path.stat().st_size
    effective_workers = (
        workers if (workers > 1 and max_samples is None and file_size >= 4 * 1024 * 1024) else 1
    )
    chunks = _compute_line_chunks(sample_train_path, effective_workers) if max_samples is None else [(0, file_size)]
    tasks = [
        (str(sample_train_path), s, e, all_train_common_ids, selected_light, max_samples)
        for s, e in chunks
    ]

    if len(tasks) == 1:
        results = [_fit_sample_chunk(tasks[0])]
    else:
        with ProcessPoolExecutor(max_workers=effective_workers) as pool:
            results = list(pool.map(_fit_sample_chunk, tasks))

    vocab_counts: dict[str, Counter[str]] = {fid: Counter() for fid in FIELD_IDS}
    common_train_ref_count: Counter[str] = Counter()
    user_train_stats: dict[str, dict[str, int]] = {}
    global_tracker = SampleIdTracker(initial_capacity=1_000_000)
    fit_stats: Counter[str] = Counter()

    for local_vc, local_ref, local_ustats, local_tracker, local_stats in results:
        global_tracker.merge_or_raise(local_tracker, sample_train_path.name)
        fit_stats.update(local_stats)
        common_train_ref_count.update(local_ref)
        for fid, cnt in local_vc.items():
            vocab_counts[fid].update(cnt)
        for uid, (exp_c, clk_c) in local_ustats.items():
            rec = user_train_stats.get(uid)
            if rec is None:
                user_train_stats[uid] = {"exposures": exp_c, "clicks": clk_c}
            else:
                rec["exposures"] += exp_c
                rec["clicks"] += clk_c

    if verbose:
        print(
            f"  sample_train scanned: {fit_stats['train_source_scanned']:,} rows "
            f"(train={fit_stats['train_fit_rows']:,}, val={fit_stats['val_rows_seen']:,}) "
            f"in {time.monotonic() - t0:.1f}s ({effective_workers} workers)",
            flush=True,
        )

    # 并行汇总公共表在 train 中被引用的特征频次
    t1 = time.monotonic()
    common_items = [
        (cid, selected_train_common[cid].user_id, selected_train_common[cid].byte_offset, ref_cnt)
        for cid, ref_cnt in common_train_ref_count.items()
    ]
    c_workers = workers if (workers > 1 and len(common_items) >= 2000) else 1
    if c_workers == 1:
        c_results = [_fit_common_vocab_batch((str(common_train_path), common_items))]
    else:
        batch_size = (len(common_items) + c_workers - 1) // c_workers
        c_tasks = [
            (str(common_train_path), common_items[i : i + batch_size])
            for i in range(0, len(common_items), batch_size)
        ]
        with ProcessPoolExecutor(max_workers=c_workers) as pool:
            c_results = list(pool.map(_fit_common_vocab_batch, c_tasks))

    for local_vc in c_results:
        for fid, cnt in local_vc.items():
            vocab_counts[fid].update(cnt)

    if verbose:
        print(
            f"  common_train vocab aggregated ({len(common_items):,} referenced rows) "
            f"in {time.monotonic() - t1:.1f}s ({c_workers} workers)",
            flush=True,
        )

    vocabs, vocab_stats = build_vocabularies(vocab_counts, config["encoding"]["min_frequency"])
    return vocabs, vocab_stats, user_train_stats, dict(fit_stats)


def _require_pyarrow():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as error:
        raise RuntimeError(
            "pyarrow is required to write Parquet files; run inside the `llmrec` environment."
        ) from error
    return pa, pq


def _make_common_schema(pa):
    fields = [
        ("common_idx", pa.int32()),
        ("common_id", pa.string()),
        ("split", pa.string()),
        ("user_id_raw", pa.string()),
    ]
    for fid in COMMON_FIELDS:
        fields.append((f"f_{fid}_ids", pa.list_(pa.int32())))
        fields.append((f"f_{fid}_vals", pa.list_(pa.float32())))
    return pa.schema(fields)


def _make_sample_schema(pa):
    fields = [
        ("sample_id", pa.string()),
        ("click", pa.int8()),
        ("conversion", pa.int8()),
        ("common_idx", pa.int32()),
    ]
    for fid in SAMPLE_FIELDS:
        fields.append((f"f_{fid}_ids", pa.list_(pa.int32())))
        fields.append((f"f_{fid}_vals", pa.list_(pa.float32())))
    return pa.schema(fields)


def _encode_common_batch(args: tuple[str, list[SelectedCommonMeta], dict[str, dict[str, int]]]):
    """并行校验并编码一批入选公共行，返回列式字典与每条记录的域指标。"""
    common_path_str, batch, vocabs = args
    common_path = Path(common_path_str)
    columns: dict[str, list] = {
        "common_idx": [],
        "common_id": [],
        "split": [],
        "user_id_raw": [],
    }
    for fid in COMMON_FIELDS:
        columns[f"f_{fid}_ids"] = []
        columns[f"f_{fid}_vals"] = []
    common_metrics: dict[str, dict[str, tuple[int, int, int]]] = {}

    with common_path.open("rb") as stream:
        for meta in batch:
            stream.seek(meta.byte_offset)
            line = stream.readline()
            try:
                common = parse_common(line)
                if common.common_id != meta.common_id:
                    raise ValueError(f"expected common_id={meta.common_id!r}, got {common.common_id!r}")
                unknown = set(common.features) - set(FIELD_IDS)
                if unknown:
                    raise ValueError(f"unknown feature fields: {sorted(unknown)}")
                unexpected_side = set(common.features) - COMMON_FIELD_SET
                if unexpected_side:
                    raise ValueError(f"unexpected sample-side fields in common table: {sorted(unexpected_side)}")
                parsed_uid = _extract_user_id_from_parsed(common.features)
                if parsed_uid != meta.user_id:
                    raise ValueError(f"fast user_id mismatch: fast={meta.user_id!r}, parsed={parsed_uid!r}")
            except ValueError as error:
                raise ValueError(f"{common_path.name}:byte@{meta.byte_offset}: {error}") from error

            ids_map, vals_map, metrics = encode_field_subset(common.features, COMMON_FIELDS, vocabs)
            common_metrics[meta.common_id] = metrics
            columns["common_idx"].append(meta.common_idx)
            columns["common_id"].append(meta.common_id)
            columns["split"].append(meta.split)
            columns["user_id_raw"].append(meta.user_id)
            for fid in COMMON_FIELDS:
                columns[f"f_{fid}_ids"].append(ids_map[fid])
                columns[f"f_{fid}_vals"].append(vals_map[fid])

    return columns, common_metrics


def _write_common_parquet(
    common_path: Path,
    selected_common: dict[str, SelectedCommonMeta],
    vocabs: dict[str, dict[str, int]],
    output_path: Path,
    compression: str,
    workers: int = 1,
    verbose: bool = False,
) -> dict[str, dict[str, tuple[int, int, int]]]:
    """并行校验、编码并写出解耦的公共特征 Parquet，按 common_idx 严格有序。"""
    t0 = time.monotonic()
    pa, pq = _require_pyarrow()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    schema = _make_common_schema(pa)

    ordered = sorted(selected_common.values(), key=lambda item: item.common_idx)
    c_workers = workers if (workers > 1 and len(ordered) >= 2000) else 1
    if c_workers == 1:
        batch_results = [_encode_common_batch((str(common_path), ordered, vocabs))]
    else:
        batch_size = (len(ordered) + c_workers - 1) // c_workers
        tasks = [
            (str(common_path), ordered[i : i + batch_size], vocabs)
            for i in range(0, len(ordered), batch_size)
        ]
        with ProcessPoolExecutor(max_workers=c_workers) as pool:
            batch_results = list(pool.map(_encode_common_batch, tasks))

    tables = []
    common_metrics: dict[str, dict[str, tuple[int, int, int]]] = {}
    for cols, metrics in batch_results:
        tables.append(pa.table(cols, schema=schema))
        common_metrics.update(metrics)

    full_table = pa.concat_tables(tables) if len(tables) > 1 else tables[0]
    pq.write_table(full_table, output_path, compression=compression)
    if verbose:
        size_mb = output_path.stat().st_size / (1024 * 1024)
        print(
            f"  wrote {output_path.name}: {len(ordered):,} rows ({size_mb:.1f} MiB) "
            f"in {time.monotonic() - t0:.1f}s ({c_workers} workers)",
            flush=True,
        )
    return common_metrics


class _ShardWriter:
    def __init__(self, split_dir: Path, rows_per_shard: int, compression: str, prefix: str = "part"):
        pa, pq = _require_pyarrow()
        self._pa = pa
        self._pq = pq
        self._schema = _make_sample_schema(pa)
        self._split_dir = split_dir
        self._split_dir.mkdir(parents=True, exist_ok=True)
        self._rows_per_shard = rows_per_shard
        self._compression = compression
        self._prefix = prefix
        self._shard_idx = 0
        self._total_rows = 0
        self._paths: list[Path] = []
        self._buf = self._empty_buffer()

    @staticmethod
    def _empty_buffer() -> dict[str, list]:
        buf: dict[str, list] = {"sample_id": [], "click": [], "conversion": [], "common_idx": []}
        for fid in SAMPLE_FIELDS:
            buf[f"f_{fid}_ids"] = []
            buf[f"f_{fid}_vals"] = []
        return buf

    def append(
        self,
        sample_id: str,
        click: int,
        conversion: int,
        common_idx: int,
        ids_map: dict[str, list[int]],
        vals_map: dict[str, list[float]],
    ) -> None:
        self._buf["sample_id"].append(sample_id)
        self._buf["click"].append(click)
        self._buf["conversion"].append(conversion)
        self._buf["common_idx"].append(common_idx)
        for fid in SAMPLE_FIELDS:
            self._buf[f"f_{fid}_ids"].append(ids_map[fid])
            self._buf[f"f_{fid}_vals"].append(vals_map[fid])
        self._total_rows += 1
        if len(self._buf["sample_id"]) >= self._rows_per_shard:
            self.flush()

    def flush(self) -> None:
        if not self._buf["sample_id"]:
            return
        shard_path = self._split_dir / f"{self._prefix}-{self._shard_idx:05d}.parquet"
        table = self._pa.table(self._buf, schema=self._schema)
        self._pq.write_table(table, shard_path, compression=self._compression)
        self._paths.append(shard_path)
        self._shard_idx += 1
        self._buf = self._empty_buffer()

    @property
    def paths(self) -> list[Path]:
        return self._paths


def _encode_sample_chunk(args):
    """并行编码样本表的一个字节块并直接写出局部 Parquet 分片。"""
    (
        worker_id,
        sample_path_str,
        start,
        end,
        source_split,
        all_common_ids,
        selected_light,
        common_metrics,
        vocabs,
        out_samples_dir_str,
        rows_per_shard,
        compression,
        max_samples,
    ) = args
    sample_path = Path(sample_path_str)
    out_samples_dir = Path(out_samples_dir_str)
    target_splits = ("train", "validation") if source_split == "train" else ("test",)

    writers = {
        sp: _ShardWriter(out_samples_dir / sp, rows_per_shard, compression, prefix=f"tmp-w{worker_id:02d}")
        for sp in target_splits
    }
    label_counts = {sp: Counter() for sp in target_splits}
    missing_rows = {sp: Counter() for sp in target_splits}
    unk_entries = {sp: Counter() for sp in target_splits}
    total_entries = {sp: Counter() for sp in target_splits}
    referenced_commons = {sp: set() for sp in target_splits}
    referenced_users = {sp: set() for sp in target_splits}
    source_counts = Counter()
    quarantine_records: list[dict] = []
    tracker = SampleIdTracker(initial_capacity=256_000)

    with sample_path.open("rb") as stream:
        stream.seek(start)
        offset = start
        local_row = 0
        while offset < end:
            if max_samples is not None and local_row >= max_samples:
                break
            line = stream.readline()
            if not line:
                break
            line_offset = offset
            offset += len(line)
            local_row += 1
            context = f"{sample_path.name}:byte@{line_offset}"
            sample_id, click, conversion, common_id = _parse_sample_prefix(line, context)
            tracker.add_or_raise(sample_id, context)
            if common_id not in all_common_ids:
                raise ValueError(f"{context}: missing common_feature_id={common_id!r}")
            source_counts["scanned"] += 1
            if click == 0 and conversion == 1:
                source_counts["raw_quarantined_all"] += 1

            sel = selected_light.get(common_id)
            if sel is None:
                source_counts["not_selected"] += 1
                continue

            try:
                sample = parse_sample(line)
                action = sample_action(sample)
                unexpected_side = set(sample.features) - SAMPLE_FIELD_SET
                if unexpected_side:
                    raise ValueError(f"unexpected common-side fields in sample table: {sorted(unexpected_side)}")
            except ValueError as error:
                raise ValueError(f"{context}: {error}") from error

            common_idx, split, user_id = sel
            if action == "quarantine":
                source_counts["selected_quarantined"] += 1
                quarantine_records.append(
                    {
                        "source_split": source_split,
                        "local_row": local_row,
                        "sample_id": sample.sample_id,
                        "common_id": sample.common_id,
                        "split_if_kept": split,
                        "reason": "click_0_conversion_1",
                    }
                )
                continue

            source_counts["written"] += 1
            label_counts[split][f"{sample.click},{sample.conversion}"] += 1
            referenced_commons[split].add(common_id)
            if user_id is not None:
                referenced_users[split].add(user_id)

            ids_map, vals_map, s_metrics = encode_field_subset(sample.features, SAMPLE_FIELDS, vocabs)
            writers[split].append(sample.sample_id, sample.click, sample.conversion, common_idx, ids_map, vals_map)

            for fid, (is_miss, unk_cnt, entry_cnt) in s_metrics.items():
                missing_rows[split][fid] += is_miss
                unk_entries[split][fid] += unk_cnt
                total_entries[split][fid] += entry_cnt
            for fid, (is_miss, unk_cnt, entry_cnt) in common_metrics[common_id].items():
                missing_rows[split][fid] += is_miss
                unk_entries[split][fid] += unk_cnt
                total_entries[split][fid] += entry_cnt

    for sp in target_splits:
        writers[sp].flush()

    return {
        "local_rows": local_row,
        "tracker": tracker,
        "source_counts": source_counts,
        "label_counts": label_counts,
        "missing_rows": missing_rows,
        "unk_entries": unk_entries,
        "total_entries": total_entries,
        "referenced_commons": referenced_commons,
        "referenced_users": referenced_users,
        "quarantine_records": quarantine_records,
        "shard_paths": {sp: [str(p) for p in writers[sp].paths] for sp in target_splits},
    }


def _encode_samples_source(
    sample_path: Path,
    source_split: str,
    all_common_ids: set[str],
    selected_common: dict[str, SelectedCommonMeta],
    common_metrics: dict[str, dict[str, tuple[int, int, int]]],
    vocabs: dict[str, dict[str, int]],
    out_samples_dir: Path,
    rows_per_shard: int,
    compression: str,
    quarantine_stream,
    max_samples: int | None,
    workers: int = 1,
    verbose: bool = False,
) -> dict:
    """Pass 2b：并行编码样本表，按顺序规范化分片命名并汇总精确统计。"""
    t0 = time.monotonic()
    target_splits = ("train", "validation") if source_split == "train" else ("test",)
    selected_light = {
        cid: (meta.common_idx, meta.split, meta.user_id) for cid, meta in selected_common.items()
    }
    file_size = sample_path.stat().st_size
    effective_workers = (
        workers if (workers > 1 and max_samples is None and file_size >= 4 * 1024 * 1024) else 1
    )
    chunks = _compute_line_chunks(sample_path, effective_workers) if max_samples is None else [(0, file_size)]
    tasks = [
        (
            idx,
            str(sample_path),
            s,
            e,
            source_split,
            all_common_ids,
            selected_light,
            common_metrics,
            vocabs,
            str(out_samples_dir),
            rows_per_shard,
            compression,
            max_samples,
        )
        for idx, (s, e) in enumerate(chunks)
    ]

    if len(tasks) == 1:
        chunk_results = [_encode_sample_chunk(tasks[0])]
    else:
        with ProcessPoolExecutor(max_workers=effective_workers) as pool:
            chunk_results = list(pool.map(_encode_sample_chunk, tasks))

    source_counts = Counter()
    label_counts = {sp: Counter() for sp in target_splits}
    missing_rows = {sp: Counter() for sp in target_splits}
    unk_entries = {sp: Counter() for sp in target_splits}
    total_entries = {sp: Counter() for sp in target_splits}
    referenced_commons = {sp: set() for sp in target_splits}
    referenced_users = {sp: set() for sp in target_splits}
    global_tracker = SampleIdTracker(initial_capacity=1_000_000)
    shard_counts = {sp: 0 for sp in target_splits}

    row_base = 0
    for res in chunk_results:
        global_tracker.merge_or_raise(res["tracker"], sample_path.name)
        source_counts.update(res["source_counts"])
        for rec in res["quarantine_records"]:
            rec_out = {
                "source_split": rec["source_split"],
                "line_number": row_base + rec["local_row"],
                "sample_id": rec["sample_id"],
                "common_id": rec["common_id"],
                "split_if_kept": rec["split_if_kept"],
                "reason": rec["reason"],
            }
            quarantine_stream.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
        for sp in target_splits:
            label_counts[sp].update(res["label_counts"][sp])
            missing_rows[sp].update(res["missing_rows"][sp])
            unk_entries[sp].update(res["unk_entries"][sp])
            total_entries[sp].update(res["total_entries"][sp])
            referenced_commons[sp].update(res["referenced_commons"][sp])
            referenced_users[sp].update(res["referenced_users"][sp])
            for raw_p in res["shard_paths"][sp]:
                src_p = Path(raw_p)
                dst_p = src_p.parent / f"part-{shard_counts[sp]:05d}.parquet"
                src_p.rename(dst_p)
                shard_counts[sp] += 1
        row_base += res["local_rows"]

    if verbose:
        print(
            f"  [{source_split}] samples encoded: {source_counts['written']:,}/{source_counts['scanned']:,} "
            f"written ({shard_counts}) in {time.monotonic() - t0:.1f}s ({effective_workers} workers)",
            flush=True,
        )

    return {
        "source_counts": dict(source_counts),
        "label_counts": {sp: {k: label_counts[sp][k] for k in ("0,0", "0,1", "1,0", "1,1")} for sp in target_splits},
        "missing_rows": {sp: {fid: missing_rows[sp][fid] for fid in FIELD_IDS} for sp in target_splits},
        "unk_entries": {sp: {fid: unk_entries[sp][fid] for fid in FIELD_IDS} for sp in target_splits},
        "total_entries": {sp: {fid: total_entries[sp][fid] for fid in FIELD_IDS} for sp in target_splits},
        "referenced_commons": {sp: len(referenced_commons[sp]) for sp in target_splits},
        "referenced_users": referenced_users,
        "shard_counts": shard_counts,
    }


def _partition_rates(label_counts: dict[str, int]) -> dict[str, float | int | None]:
    n00, n01, n10, n11 = (label_counts[k] for k in ("0,0", "0,1", "1,0", "1,1"))
    total = n00 + n01 + n10 + n11
    clicks = n10 + n11
    return {
        "rows": total,
        "clicks": clicks,
        "conversions": n11,
        "ctr": clicks / total if total else None,
        "cvr": n11 / clicks if clicks else None,
        "ctcvr": n11 / total if total else None,
    }


def build_v2_dataset(
    config: dict,
    output_dir: Path | None = None,
    max_samples: int | None = None,
    workers: int = 8,
    verbose: bool = True,
) -> dict:
    """端到端构建 Ali-CCP v2 解耦分片 Parquet 数据集与元数据。"""
    t_total = time.monotonic()
    if config["protocol_version"] != 2:
        raise ValueError("build_v2_dataset requires protocol_version == 2")
    raw_dir = Path(config["raw_data_dir"])
    out_dir = Path(output_dir) if output_dir is not None else Path(config["processed_data_dir"])
    if out_dir.resolve().is_relative_to(raw_dir.resolve()):
        raise ValueError("output directory must be outside raw_data_dir")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 清理旧分片防止新旧产物混杂
    for sub in ("samples/train", "samples/validation", "samples/test"):
        sub_dir = out_dir / sub
        if sub_dir.exists():
            for old_file in sub_dir.glob("*.parquet"):
                old_file.unlink()

    if verbose:
        print(f"[1/4] Scanning common_features_{{train,test}}.csv (workers={workers}) ...", flush=True)
    all_common_train, sel_common_train, cstats_train = scan_common_table(
        raw_dir / "common_features_train.csv", "train", config, workers=workers, verbose=verbose
    )
    all_common_test, sel_common_test, cstats_test = scan_common_table(
        raw_dir / "common_features_test.csv", "test", config, workers=workers, verbose=verbose
    )

    if verbose:
        print("[2/4] Fitting per-field vocabularies on train split only ...", flush=True)
    vocabs, vocab_stats, user_train_stats, fit_stats = fit_train_vocab_and_stats(
        raw_dir / "sample_skeleton_train.csv",
        raw_dir / "common_features_train.csv",
        all_common_train,
        sel_common_train,
        config,
        max_samples=max_samples,
        workers=workers,
        verbose=verbose,
    )
    if verbose:
        total_vocab = sum(v["vocab_size"] for v in vocab_stats.values())
        print(f"  total vocab entries across 23 fields: {total_vocab:,}", flush=True)

    if verbose:
        print("[3/4] Writing decoupled common Parquet tables ...", flush=True)
    compression = config["storage"]["compression"]
    common_metrics_train = _write_common_parquet(
        raw_dir / "common_features_train.csv",
        sel_common_train,
        vocabs,
        out_dir / "common" / "train.parquet",
        compression=compression,
        workers=workers,
        verbose=verbose,
    )
    common_metrics_test = _write_common_parquet(
        raw_dir / "common_features_test.csv",
        sel_common_test,
        vocabs,
        out_dir / "common" / "test.parquet",
        compression=compression,
        workers=workers,
        verbose=verbose,
    )

    if verbose:
        print("[4/4] Encoding and writing sharded sample Parquet tables ...", flush=True)
    rows_per_shard = config["storage"]["rows_per_shard"]
    quarantine_path = out_dir / "quarantine.jsonl"
    with quarantine_path.open("w", encoding="utf-8") as qstream:
        res_train = _encode_samples_source(
            raw_dir / "sample_skeleton_train.csv",
            "train",
            all_common_train,
            sel_common_train,
            common_metrics_train,
            vocabs,
            out_dir / "samples",
            rows_per_shard,
            compression,
            qstream,
            max_samples=max_samples,
            workers=workers,
            verbose=verbose,
        )
        res_test = _encode_samples_source(
            raw_dir / "sample_skeleton_test.csv",
            "test",
            all_common_test,
            sel_common_test,
            common_metrics_test,
            vocabs,
            out_dir / "samples",
            rows_per_shard,
            compression,
            qstream,
            max_samples=max_samples,
            workers=workers,
            verbose=verbose,
        )

    train_users = res_train["referenced_users"]["train"]
    val_users = res_train["referenced_users"]["validation"]
    test_users = res_test["referenced_users"]["test"]
    assert not (train_users & val_users), "train and validation users must be strictly disjoint in v2"

    partitions = {}
    for sp, src_res in (("train", res_train), ("validation", res_train), ("test", res_test)):
        rates = _partition_rates(src_res["label_counts"][sp])
        rows = rates["rows"]
        field_quality = {}
        for fid in FIELD_IDS:
            miss = src_res["missing_rows"][sp][fid]
            unk = src_res["unk_entries"][sp][fid]
            tot = src_res["total_entries"][sp][fid]
            field_quality[fid] = {
                "missing_rows": miss,
                "missing_rate": miss / rows if rows else 0.0,
                "unk_entries": unk,
                "total_entries": tot,
                "unk_rate": unk / tot if tot else 0.0,
            }
        partitions[sp] = {
            **rates,
            "label_counts": src_res["label_counts"][sp],
            "shards": src_res["shard_counts"][sp],
            "referenced_common_rows": src_res["referenced_commons"][sp],
            "unique_users_101": len(src_res["referenced_users"][sp]),
            "field_quality": field_quality,
        }

    test_overlap_users = len(train_users & test_users)
    elapsed_sec = round(time.monotonic() - t_total, 2)
    metadata = {
        "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        "elapsed_seconds": elapsed_sec,
        "protocol_sha256": protocol_fingerprint(config),
        "config": config,
        "scope": {
            "mode": "prefix_smoke" if max_samples is not None else "full_files",
            "max_samples_per_source": max_samples,
            "workers": workers,
        },
        "fields": {
            "common_fields": list(COMMON_FIELDS),
            "sample_fields": list(SAMPLE_FIELDS),
        },
        "sources": {
            "train": {
                "total_common_rows": cstats_train["total_common_rows"],
                "selected_common_rows": cstats_train["selected_common_rows"],
                "selected_missing_user_common_rows": cstats_train["selected_missing_user_common_rows"],
                **res_train["source_counts"],
            },
            "test": {
                "total_common_rows": cstats_test["total_common_rows"],
                "selected_common_rows": cstats_test["selected_common_rows"],
                "selected_missing_user_common_rows": cstats_test["selected_missing_user_common_rows"],
                **res_test["source_counts"],
            },
        },
        "user_overlap": {
            "train_val_user_overlap": len(train_users & val_users),
            "train_test_user_overlap": test_overlap_users,
            "test_user_warm_ratio": test_overlap_users / len(test_users) if test_users else 0.0,
        },
        "vocab_stats": vocab_stats,
        "partitions": partitions,
    }

    (out_dir / "vocab.json").write_text(
        json.dumps(
            {
                "protocol_sha256": metadata["protocol_sha256"],
                "reserved_indices": config["encoding"]["reserved_indices"],
                "vocab_sizes": {fid: vocab_stats[fid]["vocab_size"] for fid in FIELD_IDS},
                "vocabs": vocabs,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (out_dir / "user_train_stats.json").write_text(
        json.dumps(user_train_stats, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if verbose:
        print(f"Finished build_v2_dataset in {elapsed_sec:.1f}s.", flush=True)
    return metadata


def render_markdown_report(metadata: dict) -> str:
    """将预处理元数据渲染为易核对的 Markdown 报告。"""
    scope = metadata["scope"]
    lines = [
        f"# Ali-CCP 数据预处理报告（{metadata['config']['name']}）",
        "",
        f"- **执行时间**：{metadata['created_at']}（耗时：{metadata.get('elapsed_seconds', 'N/A')} 秒）",
        f"- **协议指纹（SHA256）**：`{metadata['protocol_sha256']}`",
        f"- **扫描范围**：`{scope['mode']}`（`max_samples_per_source={scope['max_samples_per_source']}`，`workers={scope.get('workers', 1)}`）",
        "",
        "## 1. 源文件扫描与抽样统计",
        "",
        "| 原始分包 | 公共表总行数 | 入选公共行数 | 扫描曝光行数 | 全量 (0,1) 异常 | 子集隔离 (0,1) | 最终写入曝光 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for src in ("train", "test"):
        s = metadata["sources"][src]
        lines.append(
            f"| {src} | {s['total_common_rows']:,} | {s['selected_common_rows']:,} | "
            f"{s.get('scanned', 0):,} | {s.get('raw_quarantined_all', 0):,} | "
            f"{s.get('selected_quarantined', 0):,} | {s.get('written', 0):,} |"
        )

    lines += [
        "",
        "## 2. 分区样本量、标签分布与转化指标",
        "",
        "| 分区 | 曝光数 | 分片数 | 唯一用户数 (`101`) | 点击数 | 转化数 | CTR | 条件 CVR | CTCVR |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sp in ("train", "validation", "test"):
        p = metadata["partitions"][sp]
        ctr = f"{p['ctr']:.4%}" if p["ctr"] is not None else "N/A"
        cvr = f"{p['cvr']:.4%}" if p["cvr"] is not None else "N/A"
        ctcvr = f"{p['ctcvr']:.4%}" if p["ctcvr"] is not None else "N/A"
        lines.append(
            f"| {sp} | {p['rows']:,} | {p['shards']} | {p['unique_users_101']:,} | "
            f"{p['clicks']:,} | {p['conversions']:,} | {ctr} | {cvr} | {ctcvr} |"
        )

    ov = metadata["user_overlap"]
    lines += [
        "",
        "## 3. 防泄漏与跨时间用户连续性校验",
        "",
        f"- **`train` vs `validation` 唯一用户交集**：**{ov['train_val_user_overlap']}**（必须为 0，用户级严格隔离）",
        f"- **`train` vs `test` 唯一用户交集**：**{ov['train_test_user_overlap']:,}**（占 `test` 唯一用户的 **{ov['test_user_warm_ratio']:.2%}**，保留真实老用户/冷启动分布）",
        "",
        "## 4. 词表规模与各分区 UNK / MISSING 比例（仅在 train 拟合）",
        "",
        "| 特征域 | 归属表 | 词表大小 | train UNK 率 | val UNK 率 | test UNK 率 | train MISSING 率 | test MISSING 率 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for fid in FIELD_IDS:
        side = "common" if fid in COMMON_FIELD_SET else "sample"
        vsize = metadata["vocab_stats"][fid]["vocab_size"]
        tr_q = metadata["partitions"]["train"]["field_quality"][fid]
        va_q = metadata["partitions"]["validation"]["field_quality"][fid]
        te_q = metadata["partitions"]["test"]["field_quality"][fid]
        lines.append(
            f"| `{fid}` | {side} | {vsize:,} | {tr_q['unk_rate']:.2%} | {va_q['unk_rate']:.2%} | "
            f"{te_q['unk_rate']:.2%} | {tr_q['missing_rate']:.2%} | {te_q['missing_rate']:.2%} |"
        )
    lines.append("")
    return "\n".join(lines)
