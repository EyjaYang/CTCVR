import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.protocol import load_protocol, assign_split

config = load_protocol(Path("../../configs/data_v1.json"))

# 构造两个不同样本，但共用一个公共特征键。
# 这里假设它们已经进入开发子集，只检查之后的集合划分。
samples = [
    {"sample_id": "sample_A", "common_id": "0e71ffdbee24754a"},
    {"sample_id": "sample_B", "common_id": "0e71ffdbee24754a"},
    {"sample_id": "sample_C", "common_id": "0e71ffdbee24754d"},
]

results = []

for sample in samples:
    split = assign_split(
        sample["common_id"],
        "train",  # 表示来自原始 train 分包
        config,
    )
    results.append(split)
    print(sample["sample_id"], sample["common_id"], split)

assert results[0] == results[1], "同一公共键被分到了不同集合"

# 原始 test 分包中的样本始终留在 test。
assert assign_split(samples[0]["common_id"], "test", config) == "test"

print("分组检查通过")