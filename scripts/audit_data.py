"""小规模前缀审计；从项目根目录用 python -m scripts.audit_data 运行。"""

import argparse
from collections import Counter
from datetime import datetime
from itertools import islice
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

from src.data.ali_ccp import FIELD_IDS, parse_common, parse_sample


def audit_file(path: Path, kind: str, limit: int, common_lookup=None):
    """只保存公共行摘要，不把数百万个公共特征条目常驻内存。"""
    parser = parse_common if kind == "common" else parse_sample
    counts, labels, field_rows = Counter(), Counter(), Counter()
    sizes, errors, seen_keys, duplicate_keys = [], [], set(), set()
    lookup, field_entries = {}, Counter()
    issue_examples = {"chain_anomaly": [], "missing_user_id": [], "missing_item_id": []}
    joins = {
        "verified_rows": 0,
        "unverified_rows": 0,
        "ambiguous_rows": 0,
        "example": None,
    }
    common_index, common_duplicates = common_lookup or ({}, set())

    with path.open("rb") as stream:
        for line_number, line in enumerate(islice(stream, limit), 1):
            counts["rows_read"] += 1
            try:
                row = parser(line)
            except ValueError as error:
                counts["parse_error_rows"] += 1
                if len(errors) < 5:
                    errors.append({"line": line_number, "error": str(error)})
                continue

            counts["parsed_rows"] += 1
            key = row.common_id if kind == "common" else row.sample_id
            if key in seen_keys:
                counts["duplicate_key_rows"] += 1
                duplicate_keys.add(key)
            seen_keys.add(key)
            size = sum(map(len, row.features.values()))
            sizes.append(size)
            field_rows.update(row.features.keys())
            field_entries.update({field: len(items) for field, items in row.features.items()})
            counts["multi_value_rows"] += any(len(items) > 1 for items in row.features.values())
            for items in row.features.values():
                for _, value in items:
                    counts["zero_weight_entries"] += value == 0
                    counts["negative_weight_entries"] += value < 0

            if kind == "common":
                user_ids = [feature_id for feature_id, _ in row.features.get("101", [])]
                counts["missing_user_id_rows"] += not user_ids
                if not user_ids and len(issue_examples["missing_user_id"]) < 5:
                    issue_examples["missing_user_id"].append({"line": line_number, "common_id": key})
                lookup[key] = {
                    "common_line": line_number, "feature_count": size, "user_ids": user_ids,
                }
                continue

            labels[f"{row.click},{row.conversion}"] += 1
            counts["chain_anomaly_rows"] += row.click == 0 and row.conversion == 1
            counts["missing_item_id_rows"] += "205" not in row.features
            if row.click == 0 and row.conversion == 1 and len(issue_examples["chain_anomaly"]) < 5:
                issue_examples["chain_anomaly"].append({"line": line_number, "sample_id": key})
            if "205" not in row.features and len(issue_examples["missing_item_id"]) < 5:
                issue_examples["missing_item_id"].append({"line": line_number, "sample_id": key})
            if row.common_id in common_duplicates:
                joins["ambiguous_rows"] += 1
            elif row.common_id not in common_index:
                # 公共表仅检查前缀：这里是“未核验”，不能写成“原数据关联缺失”。
                joins["unverified_rows"] += 1
            else:
                joins["verified_rows"] += 1
                if joins["example"] is None:
                    common = common_index[row.common_id]
                    joins["example"] = {
                        "sample_line": line_number,
                        "sample_id": row.sample_id,
                        "common_feature_id": row.common_id,
                        "common_line": common["common_line"],
                        "user_ids": common["user_ids"],
                        "item_ids": [fid for fid, _ in row.features.get("205", [])],
                        "click": row.click, "conversion": row.conversion,
                        "sample_feature_count": size,
                        "common_feature_count": common["feature_count"],
                        "joined_feature_count": size + common["feature_count"],
                    }

    summary = {
        "file": path.name,
        "file_bytes": path.stat().st_size,
        "scope": "prefix_not_random_sample",
        "row_limit": limit,
        **{key: counts[key] for key in [
            "rows_read", "parsed_rows", "parse_error_rows", "duplicate_key_rows",
            "multi_value_rows", "zero_weight_entries", "negative_weight_entries",
        ]},
        "error_examples": errors,
        "issue_examples": issue_examples,
        "feature_count": {
            "min": min(sizes, default=None), "max": max(sizes, default=None),
            "mean": sum(sizes) / len(sizes) if sizes else None,
        },
        "field_present_rows": dict(sorted(field_rows.items())),
        "field_entries": dict(sorted(field_entries.items())),
        "unknown_fields": sorted(set(field_rows) - set(FIELD_IDS)),
    }
    if kind == "common":
        summary["missing_user_id_rows"] = counts["missing_user_id_rows"]
    else:
        summary.update({
            "label_counts": {key: labels[key] for key in ["0,0", "0,1", "1,0", "1,1"]},
            "chain_anomaly_rows": counts["chain_anomaly_rows"],
            "missing_item_id_rows": counts["missing_item_id_rows"],
            "ctr": (labels["1,0"] + labels["1,1"]) / len(sizes) if sizes else None,
            "conversion_positive_rate": (labels["0,1"] + labels["1,1"]) / len(sizes) if sizes else None,
            "joins": joins,
        })
    return summary, (lookup, duplicate_keys)


def write_markdown(report: dict, output: Path):
    lines = [
        "# 第一步：Ali-CCP 小规模数据审计", "",
        f"执行时间：{report['created_at']}。Python：`{report['python']}`。", "",
        "范围：每个 CSV 的前缀，未随机抽样，未修改或过滤原文件；这些结果不代表全量分布。",
        "比例只以成功解析的样本行为分母，解析失败行单独计数。", "",
        "## 1. 文件解析", "",
        "| 文件 | 读取行数 | 解析失败 | 前缀内重复键行数 | 平均特征条目数 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for split in report["splits"].values():
        for summary in split.values():
            mean = summary["feature_count"]["mean"]
            mean_text = f"{mean:.4f}" if mean is not None else "不可计算"
            lines.append(
                f"| `{summary['file']}` | {summary['rows_read']:,} | "
                f"{summary['parse_error_rows']:,} | {summary['duplicate_key_rows']:,} | {mean_text} |"
            )
    lines += ["", "## 2. 样本表标签", "",
              "| 原始分包 | (0,0) | (0,1) | (1,0) | (1,1) | 点击率 | 转化标签正例占比 |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, split in report["splits"].items():
        sample = split["sample"]
        values = " | ".join(f"{count:,}" for count in sample["label_counts"].values())
        rates = [f"{sample[key]:.6%}" if sample[key] is not None else "不可计算"
                 for key in ["ctr", "conversion_positive_rate"]]
        lines.append(f"| {name} | {values} | {' | '.join(rates)} |")
    lines += ["", "`(0,1)` 是链路异常组合。这里的转化正例占比是曝光空间统计，不是点击条件下的 CVR。",
              "", "## 3. 与公共特征的关联", "",
              "| 原始分包 | 已核验关联的样本行 | 公共前缀未覆盖（未核验） | 公共前缀存在重复键（关联歧义） |",
              "| --- | ---: | ---: | ---: |"]
    for name, split in report["splits"].items():
        joins = split["sample"]["joins"]
        lines.append(f"| {name} | {joins['verified_rows']:,} | {joins['unverified_rows']:,} | {joins['ambiguous_rows']:,} |")
    lines += ["", "未核验数量不能解释为原数据缺失率。完成全量公共键索引后才能检查全量关联完整性。"]
    for name, split in report["splits"].items():
        example = split["sample"]["joins"]["example"]
        lines += ["", f"{name} 的首个实际关联例子：", "", "```json",
                  json.dumps(example, ensure_ascii=False, indent=2), "```"]
    lines += ["", "## 4. 链路异常与字段缺失", "",
              "| 原始分包 | 样本表 (0,1) | 公共表缺用户 ID 域 | 样本表缺商品 ID 域 |",
              "| --- | ---: | ---: | ---: |"]
    for name, split in report["splits"].items():
        lines.append(f"| {name} | {split['sample']['chain_anomaly_rows']:,} | "
                     f"{split['common']['missing_user_id_rows']:,} | {split['sample']['missing_item_id_rows']:,} |")
    for name, split in report["splits"].items():
        for issue in split["sample"]["issue_examples"]["chain_anomaly"]:
            lines.append(f"\n链路异常：`sample_skeleton_{name}.csv` 第 {issue['line']:,} 行，"
                         f"`sample_id={issue['sample_id']}`。")
    lines += ["", "字段缺失不等于格式错误；本轮只记录，保留全部原始记录。"
              "缺失项的示例行号见 JSON 中的 `issue_examples`。",
              "", "## 5. 当前结论边界与下一步", "",
              "- JSON 报告另含逐域出现行数、多值、未知域、缺少用户/商品 ID、权重及解析错误详情。",
              "- 格式通过不等于建模可用；异常和缺失项需要逐项解释，当前没有自动清洗。",
              "- 本轮未做全量标签统计、全量唯一性或关联检查，也未做训练划分、负采样和特征编码。",
              "- 当前表结构没有显式时间戳，不能依据样本编号、行号或历史特征排列构造时间切分。",
              "- 前缀仅用于调试；正式实验应另外固定数据子集和 train/validation/test 协议。",
              "- 下一步：固定切分与采样配置，再实现公共特征索引及分片 Parquet 预处理。", ""]
    output.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("src/data"))
    parser.add_argument("--max-samples", type=int, default=100_000)
    parser.add_argument("--max-common", type=int, default=10_000)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/audit_smoke"))
    args = parser.parse_args()
    if args.max_samples <= 0 or args.max_common <= 0:
        parser.error("row limits must be positive")
    if args.output_dir.resolve().is_relative_to(args.data_dir.resolve()):
        parser.error("output-dir must be outside the raw data directory")

    report = {
        "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        "python": sys.executable,
        "data_dir": str(args.data_dir.resolve()),
        "command": [sys.executable, "-m", "scripts.audit_data", *sys.argv[1:]],
        "splits": {},
    }
    for name in ["train", "test"]:
        common, lookup = audit_file(args.data_dir / f"common_features_{name}.csv", "common", args.max_common)
        sample, _ = audit_file(args.data_dir / f"sample_skeleton_{name}.csv", "sample", args.max_samples, lookup)
        report["splits"][name] = {"common": common, "sample": sample}
        print(f"{name}: common={common['rows_read']:,}, samples={sample['rows_read']:,}, "
              f"parse_errors={common['parse_error_rows'] + sample['parse_error_rows']:,}", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_markdown(report, args.output_dir / "audit.md")
    print(f"Reports: {args.output_dir / 'audit.md'} and {args.output_dir / 'audit.json'}")


if __name__ == "__main__":
    main()
