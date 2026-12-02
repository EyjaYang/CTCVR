"""用完整公共键索引核验 v1 子集中的样本关联。"""

import argparse
from collections import Counter
from contextlib import closing
from itertools import islice
import json
from pathlib import Path

from src.data.ali_ccp import parse_sample
from src.data.common_index import (
    SOURCES, build_common_index, check_index_source, open_common_index, read_common_at,
)
from src.data.protocol import assign_split, keep_in_subset, load_protocol, protocol_fingerprint, sample_action


def check_source(db, raw_dir: Path, source: str, config: dict, max_rows: int) -> dict:
    common_path = raw_dir / f"common_features_{source}.csv"
    indexed_rows = check_index_source(db, common_path, source)
    sample_path = raw_dir / f"sample_skeleton_{source}.csv"
    counts, groups, seen_ids = Counter(), {}, set()
    partitions = {name: Counter() for name in ("train", "validation", "test")}
    examples, missing_examples = [], []
    with sample_path.open("rb") as samples, common_path.open("rb") as common:
        for row_number, line in enumerate(islice(samples, max_rows), 1):
            counts["scanned"] += 1
            try:
                sample = parse_sample(line)
                action = sample_action(sample)
                if sample.sample_id in seen_ids:
                    raise ValueError(f"duplicate sample_id={sample.sample_id}")
            except ValueError as error:
                raise ValueError(f"{sample_path.name}:{row_number}: {error}") from error
            seen_ids.add(sample.sample_id)
            if action == "quarantine":
                counts["quarantined"] += 1
                continue
            if not keep_in_subset(sample, source, config):
                counts["not_selected"] += 1
                continue
            counts["selected"] += 1
            key = sample.common_id
            partition = partitions[assign_split(key, source, config)]
            partition["selected"] += 1
            if key not in groups:
                match = db.execute(
                    "SELECT row_number, byte_offset FROM common_keys WHERE source = ? AND key = ?",
                    (source, key),
                ).fetchone()
                if match is None:
                    groups[key] = None
                else:
                    common_row = read_common_at(common, common_path, *match, key)
                    groups[key] = ("101" in common_row.features, match[0])
            matched = groups[key]
            if matched is None:
                partition["missing_common"] += 1
                if len(missing_examples) < 5:
                    missing_examples.append({"sample_line": row_number, "common_id": key})
                continue
            has_user_id, common_line = matched
            partition["matched"] += 1
            partition["missing_user_field"] += not has_user_id
            if len(examples) < 3:
                examples.append({
                    "sample_id": sample.sample_id, "sample_line": row_number,
                    "common_id": key, "common_line": common_line,
                })
    check_index_source(db, common_path, source)
    return {
        "sample_file": sample_path.name,
        "common_file": common_path.name,
        "indexed_common_rows": indexed_rows,
        "distinct_referenced_keys": len(groups),
        "distinct_missing_keys": sum(match is None for match in groups.values()),
        "counts": {k: counts[k] for k in ("scanned", "quarantined", "not_selected", "selected")},
        "partitions": {
            name: {k: counter[k] for k in ("selected", "matched", "missing_common", "missing_user_field")}
            for name, counter in partitions.items()
        },
        "matched_examples": examples,
        "missing_examples": missing_examples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/data_v1.json"))
    parser.add_argument("--max-rows", type=int, default=100_000)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--report", type=Path, default=Path("reports/common_join/summary.json"))
    args = parser.parse_args()
    if args.max_rows <= 0:
        parser.error("--max-rows must be positive")
    config = load_protocol(args.config)
    raw_dir = Path(config["raw_data_dir"])
    index_path = args.index or Path(config["processed_data_dir"]) / "common_keys.sqlite3"
    if any(p.resolve().is_relative_to(raw_dir.resolve()) for p in (index_path, args.report)):
        parser.error("index and report must be outside the raw data directory")
    if args.report.resolve() == index_path.resolve():
        parser.error("report and index must be different files")
    if not index_path.exists():
        build_common_index(raw_dir, index_path)
    with closing(open_common_index(index_path)) as db:
        sources = {}
        for source in SOURCES:
            sources[source] = check_source(db, raw_dir, source, config, args.max_rows)
            print(f"{source}: {sources[source]['partitions']}", flush=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "protocol_sha256": protocol_fingerprint(config),
        "common_key_scope": "complete_files",
        "common_payload_scope": "distinct_referenced_keys",
        "sample_prefix_limit_per_source": args.max_rows,
        "sources": sources,
    }
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Report: {args.report}")
    if any(data["distinct_missing_keys"] or not data["counts"]["selected"] for data in sources.values()):
        raise SystemExit("Join check failed: missing common keys or empty selected subset; see the report")


if __name__ == "__main__":
    main()
