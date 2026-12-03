"""Ali-CCP 原始行解析：保留多值与权重，只校验格式，不过滤业务样本。"""

from dataclasses import dataclass
import math


FIELD_IDS = (
    "101", "109_14", "110_14", "121", "122", "124", "125", "126",
    "127", "127_14", "128", "129", "150_14", "205", "206", "207",
    "210", "216", "301", "508", "509", "702", "853",
)
# 业务四分组定义（两两互斥且完整覆盖全部 23 域，供 W4 特征分组消融与模块复用）
FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "user": (
        "101", "121", "122", "124", "125", "126", "127", "128", "129",
        "109_14", "110_14", "127_14", "150_14",
    ),
    "item": ("205", "206", "207", "210", "216"),
    "context": ("301",),
    "cross": ("508", "509", "702", "853"),
}
USER_HISTORY_FIELDS = ("109_14", "110_14", "127_14", "150_14")
# W3 DIN Target Attention 配对：(用户历史多值行为域, 候选商品对应属性域)
DIN_TARGET_PAIRS = (
    ("109_14", "206"),  # 历史类目 <-> 商品类目
    ("110_14", "207"),  # 历史店铺 <-> 商品店铺
    ("127_14", "216"),  # 历史品牌 <-> 商品品牌
    ("150_14", "210"),  # 历史意图 <-> 商品意图
)
Features = dict[str, list[tuple[str, float]]]


@dataclass(frozen=True)
class Sample:
    sample_id: str
    click: int
    conversion: int
    common_id: str
    features: Features


@dataclass(frozen=True)
class Common:
    common_id: str
    features: Features


def parse_features(blob: bytes) -> Features:
    """将 field\\x02id\\x03value 条目按域分组；同域多个条目全部保留。"""
    features: Features = {}
    if not blob:
        return features
    for entry in blob.split(b"\x01"):
        field_id, rest = entry.split(b"\x02")
        feature_id, raw_value = rest.split(b"\x03")
        if not field_id or not feature_id:
            raise ValueError("empty field_id or feature_id")
        value = float(raw_value)
        if not math.isfinite(value):
            raise ValueError("non-finite feature value")
        features.setdefault(field_id.decode("ascii"), []).append(
            (feature_id.decode("ascii"), value)
        )
    return features


def _checked_features(raw_count: bytes, blob: bytes) -> Features:
    features = parse_features(blob)
    declared = int(raw_count)
    actual = sum(len(items) for items in features.values())
    if declared < 0 or declared != actual:
        raise ValueError(f"feature_num mismatch: declared={declared}, actual={actual}")
    return features


def parse_sample(line: bytes) -> Sample:
    sample_id, click, conversion, common_id, count, blob = line.rstrip(b"\r\n").split(b",")
    if not sample_id or not common_id:
        raise ValueError("empty sample_id or common_feature_id")
    if click not in (b"0", b"1") or conversion not in (b"0", b"1"):
        raise ValueError("click and conversion must be binary labels")
    # (0, 1) 格式合法，但违反点击到转化链路；交给审计统计，不能静默丢弃。
    return Sample(
        sample_id.decode("ascii"), int(click), int(conversion),
        common_id.decode("ascii"), _checked_features(count, blob),
    )


def parse_common(line: bytes) -> Common:
    common_id, count, blob = line.rstrip(b"\r\n").split(b",")
    if not common_id:
        raise ValueError("empty common_feature_id")
    return Common(common_id.decode("ascii"), _checked_features(count, blob))
