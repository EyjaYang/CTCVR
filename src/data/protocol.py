"""数据协议 v1/v2：固定子集、组划分及样本级异常规则。"""

import hashlib
import json
from pathlib import Path

from src.data.ali_ccp import FIELD_IDS, Sample


def load_protocol(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    version = config["protocol_version"]
    if version not in (1, 2) or config["hash_algorithm"] != "blake2b_64_json_v1":
        raise ValueError("unsupported protocol version or hash algorithm")
    if type(config["seed"]) is not int:
        raise ValueError("seed must be an integer")
    for section, threshold in [("subset", "keep_buckets"), ("validation", "validation_buckets")]:
        buckets, keep = config[section]["bucket_count"], config[section][threshold]
        if type(buckets) is not int or type(keep) is not int or not 0 < keep <= buckets:
            raise ValueError(f"invalid bucket range in {section}")
    if config["validation"]["validation_buckets"] == config["validation"]["bucket_count"]:
        raise ValueError("validation cannot contain every group")
    if version == 1:
        if config["subset"]["key"] != "source_split_and_sample_id":
            raise ValueError("unsupported subset key")
        if config["validation"]["key"] != "common_feature_id":
            raise ValueError("validation must group by common_feature_id in v1")
    else:
        if config["subset"]["key"] != "user_101_or_common_feature_id":
            raise ValueError("unsupported subset key for v2")
        if config["validation"]["key"] != "user_101_or_common_feature_id":
            raise ValueError("validation must group by user_101_or_common_feature_id in v2")
    if config["negative_sampling"] != "none":
        raise ValueError("base data protocol preserves all negatives within the selected subset")
    expected_policies = {
        "invalid_click_conversion": "quarantine", "parse_error": "error",
        "missing_feature_field": "keep_with_missing_token", "unknown_feature_field": "error",
        "missing_common_key": "error", "duplicate_common_key": "error",
        "duplicate_sample_id_within_source": "error",
    }
    if config["policies"] != expected_policies:
        raise ValueError("unsupported cleaning policies; create a new protocol version when changing them")
    encoding = config["encoding"]
    if encoding["fit_on"] != "train" or encoding["vocabulary"] != "per_field":
        raise ValueError("vocabulary must be per-field and fitted on train only")
    if type(encoding["min_frequency"]) is not int or encoding["min_frequency"] < 1:
        raise ValueError("min_frequency must be a positive integer")
    if encoding["reserved_indices"] != {"PAD": 0, "UNK": 1, "MISSING": 2}:
        raise ValueError("PAD, UNK and MISSING must use distinct reserved indices 0, 1 and 2")
    if (encoding["frequency_unit"] != "training_sample_presence"
            or encoding["multi_value"] != "keep_all" or encoding["values"] != "preserve"
            or encoding["pooling"] != "weighted_mean_abs_sum" or encoding["max_tokens_per_field"] is not None):
        raise ValueError("unsupported feature representation")
    storage = config["storage"]
    if (storage["format"], storage["layout"], storage["compression"]) != ("parquet", "samples_and_common", "zstd"):
        raise ValueError("unsupported storage contract")
    if type(storage["rows_per_shard"]) is not int or storage["rows_per_shard"] <= 0:
        raise ValueError("rows_per_shard must be a positive integer")
    if Path(config["processed_data_dir"]).resolve().is_relative_to(Path(config["raw_data_dir"]).resolve()):
        raise ValueError("processed data must be outside the raw data directory")
    return config


def protocol_fingerprint(config: dict) -> str:
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def stable_bucket(namespace: str, values: list[str], seed: int, bucket_count: int) -> int:
    """JSON 编码避免字符串拼接歧义；固定摘要算法，不依赖 Python hash()。"""
    payload = json.dumps([seed, namespace, values], ensure_ascii=True, separators=(",", ":"))
    digest = hashlib.blake2b(payload.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % bucket_count


def user_group_key(user_id: str | None, common_id: str, source_split: str) -> list[str]:
    """v2 用户分桶键：有 101 用户 ID 时跨 train/test 一致分桶；缺 101 时回退到公共键。"""
    if source_split not in ("train", "test"):
        raise ValueError("source_split must be original train or test")
    if user_id:
        return ["user", user_id]
    return ["missing_user_common", source_split, common_id]


def keep_in_subset(sample: Sample, source_split: str, config: dict) -> bool:
    if config["protocol_version"] != 1:
        raise ValueError("keep_in_subset(sample, ...) is only for v1; use keep_common_in_subset for v2")
    if source_split not in ("train", "test"):
        raise ValueError("source_split must be original train or test")
    subset = config["subset"]
    bucket = stable_bucket("subset", [source_split, sample.sample_id], config["seed"], subset["bucket_count"])
    return bucket < subset["keep_buckets"]


def keep_common_in_subset(user_id: str | None, common_id: str, source_split: str, config: dict) -> bool:
    if config["protocol_version"] != 2:
        raise ValueError("keep_common_in_subset is only for v2")
    subset = config["subset"]
    group_key = user_group_key(user_id, common_id, source_split)
    bucket = stable_bucket("subset", group_key, config["seed"], subset["bucket_count"])
    return bucket < subset["keep_buckets"]


def assign_split(common_id: str, source_split: str, config: dict, user_id: str | None = None) -> str:
    if source_split == "test":
        return "test"
    if source_split != "train":
        raise ValueError("source_split must be original train or test")
    validation = config["validation"]
    if config["protocol_version"] == 1:
        group_key = [common_id]
    else:
        group_key = user_group_key(user_id, common_id, source_split)
    bucket = stable_bucket("validation", group_key, config["seed"], validation["bucket_count"])
    return "validation" if bucket < validation["validation_buckets"] else "train"


def sample_action(sample: Sample) -> str:
    """格式已由解析器核验；缺特征域可保留，未知域需先核实版本。"""
    if set(sample.features) - set(FIELD_IDS):
        raise ValueError("unknown feature field")
    return "quarantine" if sample.click == 0 and sample.conversion == 1 else "keep"
