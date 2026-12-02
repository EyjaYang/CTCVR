"""在样本表前缀上演练协议；不生成训练集、公共索引或编码后的 Parquet。"""

import argparse
from collections import Counter
from datetime import datetime
from itertools import islice
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from src.data.ali_ccp import parse_sample
from src.data.protocol import assign_split, keep_in_subset, load_protocol, protocol_fingerprint, sample_action


def preview_source(path: Path, source: str, config: dict, max_rows: int):
    counters, raw_labels = Counter(), Counter()
    partitions = {name: Counter() for name in ["train", "validation", "test"]}
    groups = {name: set() for name in partitions}
    seen_ids, quarantine_examples = set(), []
    with path.open("rb") as stream:
        for line_number, line in enumerate(islice(stream, max_rows), 1):
            counters["rows_scanned"] += 1
            try:
                sample = parse_sample(line)
                action = sample_action(sample)
            except ValueError as error:
                raise ValueError(f"{path.name}:{line_number}: {error}") from error
            if sample.sample_id in seen_ids:
                raise ValueError(f"{path.name}:{line_number}: duplicate sample_id={sample.sample_id}")
            seen_ids.add(sample.sample_id)
            raw_labels[f"{sample.click},{sample.conversion}"] += 1
            counters["missing_item_id_rows_scanned"] += "205" not in sample.features
            if action == "quarantine":
                counters["quarantined_before_subset"] += 1
                if len(quarantine_examples) < 5:
                    quarantine_examples.append({"line": line_number, "sample_id": sample.sample_id})
                continue
            if not keep_in_subset(sample, source, config):
                counters["not_in_subset"] += 1
                continue
            name = assign_split(sample.common_id, source, config)
            partitions[name][f"{sample.click},{sample.conversion}"] += 1
            groups[name].add(sample.common_id)

    counts = {key: counters[key] for key in [
        "rows_scanned", "quarantined_before_subset", "not_in_subset", "missing_item_id_rows_scanned",
    ]}
    result = {
        "file": path.name, "file_bytes": path.stat().st_size, "counts": counts,
        "raw_label_counts": {k: raw_labels[k] for k in ["0,0", "0,1", "1,0", "1,1"]},
        "quarantine_examples": quarantine_examples,
        "partitions": {
            name: {"rows": sum(labels.values()), "common_groups": len(groups[name]),
                   "label_counts": {k: labels[k] for k in ["0,0", "0,1", "1,0", "1,1"]}}
            for name, labels in partitions.items()
        },
    }
    assert counts["rows_scanned"] == (
        counts["quarantined_before_subset"] + counts["not_in_subset"]
        + sum(p["rows"] for p in result["partitions"].values())
    )
    return result, groups


def write_report(report: dict, destination: Path):
    lines = [
        "# 第二步 数据协议前缀演练", "",
        f"执行时间：{report['created_at']}。协议指纹：`{report['protocol_sha256']}`。", "",
        "本轮只扫描原始样本表前缀，应用配置中的规则进行计数；没有改写原始文件或生成训练数据。",
        "前缀内的哈希子集不代表全文件哈希子集。隔离计数发生在子集选择之前。", "",
        "## 扫描与模拟隔离", "",
        "| 原始分包 | 扫描行数 | 链路异常模拟隔离 | 未进入哈希子集 | 进入最终划分 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for source, data in report["sources"].items():
        counts = data["counts"]
        selected = sum(p["rows"] for p in data["partitions"].values())
        lines.append(f"| {source} | {counts['rows_scanned']:,} | {counts['quarantined_before_subset']:,} | "
                     f"{counts['not_in_subset']:,} | {selected:,} |")
    lines += ["", "## 划分结果", "",
              "| 原始分包 → 目标集合 | 样本数 | 公共键组数 | (0,0) | (0,1) | (1,0) | (1,1) |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for source, data in report["sources"].items():
        for name, partition in data["partitions"].items():
            labels = " | ".join(str(n) for n in partition["label_counts"].values())
            lines.append(f"| {source} → {name} | {partition['rows']:,} | {partition['common_groups']:,} | {labels} |")
    lines += ["", f"本轮官方 train 子集内，train/validation 公共键交集大小：**{report['train_validation_common_overlap']}**。",
              "这是公共记录分组隔离，不是用户完全隔离或时间切分，也不要求官方 test 的公共键与训练分包全局互斥。",
              "", "## 待下一步实现", "",
              "- 全量公共键索引、键唯一性与选定样本关联完整性检查。",
              "- 按配置生成隔离记录和分片数据；本轮只有模拟计数和最多 5 个异常示例。",
              "- 用户字段缺失检查、缺失标记、训练词表、未知类别、权重聚合和 Parquet 写入。",
              "- 单一类别或转化正例过少时不计算 AUC；本报告没有训练或模型指标。", ""]
    destination.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/data_v1.json"))
    parser.add_argument("--max-rows", type=int, default=100_000)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/protocol_preview"))
    args = parser.parse_args()
    if args.max_rows <= 0:
        parser.error("max-rows must be positive")
    config = load_protocol(args.config)
    raw = Path(config["raw_data_dir"])
    if args.output_dir.resolve().is_relative_to(raw.resolve()):
        parser.error("output-dir must be outside the raw data directory")
    report = {
        "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        "stage": "protocol_preview_only", "config": config,
        "protocol_sha256": protocol_fingerprint(config),
        "scope": {"prefix_rows_per_source": args.max_rows, "common_features_checked": False},
        "sources": {},
    }
    for source in ["train", "test"]:
        result, groups = preview_source(raw / f"sample_skeleton_{source}.csv", source, config, args.max_rows)
        report["sources"][source] = result
        if source == "train":
            overlap = len(groups["train"] & groups["validation"])
            assert overlap == 0, "train/validation common groups overlap"
            report["train_validation_common_overlap"] = overlap
        else:
            assert not groups["train"] and not groups["validation"], "official test must stay held out"
        print(source, {name: p["rows"] for name, p in result["partitions"].items()}, flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "preview.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_report(report, args.output_dir / "preview.md")
    print(f"Reports: {args.output_dir / 'preview.md'} and {args.output_dir / 'preview.json'}")


if __name__ == "__main__":
    main()
