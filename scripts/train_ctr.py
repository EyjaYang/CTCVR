"""W1 单任务 CTR 基线训练入口（LR / DeepFM）；支持单卡 RTX 4090 训练、四维评估与自动报告落盘。"""

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo

import torch

from src.data.dataloader import AliCCPBatchLoader, CommonFeatureStore, load_vocab_sizes
from src.models.baselines import DeepFMCTR, LogisticRegressionCTR
from src.train.trainer import (
    count_parameters,
    evaluate_ctr_model,
    save_json,
    set_global_seed,
    train_one_epoch_ctr,
)


def _format_metric(val: float | None, digits: int = 5) -> str:
    return f"{val:.{digits}f}" if val is not None else "N/A"


def render_ctr_markdown(summary: dict) -> str:
    lines = [
        f"# W1 CTR 基线实验报告：{summary['model_name']}",
        "",
        f"- **运行时间**：{summary['created_at']}",
        f"- **协议指纹（SHA256）**：`{summary['protocol_sha256']}`",
        f"- **随机种子**：`{summary['seed']}` | **设备**：`{summary['device']}` | **参数量**：`{summary['params']['total']:,}`",
        f"- **超参**：`batch_size={summary['hyperparams']['batch_size']}`, `lr={summary['hyperparams']['lr']}`, "
        f"`weight_decay={summary['hyperparams']['weight_decay']}`, `epochs={summary['hyperparams']['epochs']}`, "
        f"`embed_dim={summary['hyperparams'].get('embed_dim')}`, `max_hist_len={summary['hyperparams'].get('max_hist_len')}`",
        "",
        "## 1. 训练与验证曲线（按 validation AUC 选最优）",
        "",
        "| Epoch | Train Loss | Train 耗时(s) | 吞吐(samples/s) | Val AUC | Val GAUC | Val LogLoss | Val PCOC |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for h in summary["history"]:
        tr, va = h["train"], h["validation"]["overall"]
        lines.append(
            f"| {tr['epoch']} | {_format_metric(tr['train_loss'])} | {tr['elapsed_seconds']:.1f} | "
            f"{tr['samples_per_sec']:,.0f} | {_format_metric(va['auc'])} | {_format_metric(va['gauc'])} | "
            f"{_format_metric(va['logloss'])} | {_format_metric(va['pcoc'], 4)} |"
        )

    te = summary["test"]["overall"]
    g_detail = te.get("gauc_detail", {})
    lines += [
        "",
        f"## 2. 最优模型（Epoch {summary['best_epoch']}）测试集四维指标",
        "",
        "| 范围 | 曝光数 | 正例数 | AUC | GAUC | LogLoss | PCOC | GAUC 有效用户占比 | GAUC 有效样本占比 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **Test Overall** | {te['samples']:,} | {te['positives']:,} | {_format_metric(te['auc'])} | "
        f"{_format_metric(te['gauc'])} | {_format_metric(te['logloss'])} | {_format_metric(te['pcoc'], 4)} | "
        f"{g_detail.get('valid_user_ratio', 0.0):.2%} | {g_detail.get('valid_sample_ratio', 0.0):.2%} |",
    ]
    for gname, label in [
        ("cold_start", "冷启动 (`train_exp=0`)"),
        ("low_active", "低活 (`1 <= exp < 50`)"),
        ("high_active", "高活 (`exp >= 50`)"),
    ]:
        sg = summary["test"].get("subgroups", {}).get(gname)
        if not sg:
            continue
        gd = sg.get("gauc_detail", {})
        lines.append(
            f"| {label} | {sg['samples']:,} | {sg['positives']:,} | {_format_metric(sg['auc'])} | "
            f"{_format_metric(sg['gauc'])} | {_format_metric(sg['logloss'])} | {_format_metric(sg['pcoc'], 4)} | "
            f"{gd.get('valid_user_ratio', 0.0):.2%} | {gd.get('valid_sample_ratio', 0.0):.2%} |"
        )
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("lr", "deepfm"), required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/aliccp_v2_user10pct"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/w1_baselines"))
    parser.add_argument("--artifact-dir", type=Path, default=Path("artifacts/w1_baselines"))
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--embed-dim", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max-hist-len", type=int, default=64, help="Max length for 4 multi-value history fields; <=0 disables truncation")
    parser.add_argument("--global-shuffle", action="store_true", help="Load all train shards into RAM for global cross-shard shuffle")
    parser.add_argument("--run-name", type=str, default=None, help="Optional output filename stem (default: --model)")
    parser.add_argument("--use-bf16", action="store_true")
    args = parser.parse_args()

    set_global_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    meta = json.loads((args.data_dir / "metadata.json").read_text(encoding="utf-8"))
    user_train_stats = json.loads((args.data_dir / "user_train_stats.json").read_text(encoding="utf-8"))
    vocab_sizes = load_vocab_sizes(args.data_dir)
    train_ctr = float(meta["partitions"]["train"]["ctr"])
    init_bias = math.log(train_ctr / (1.0 - train_ctr))

    max_len_per_field = (
        {fid: args.max_hist_len for fid in ("109_14", "110_14", "127_14", "150_14")}
        if args.max_hist_len and args.max_hist_len > 0
        else None
    )

    print(f"Loading common_train store from {args.data_dir} (global_shuffle={args.global_shuffle}, init_bias={init_bias:.4f}) ...", flush=True)
    common_train_store = CommonFeatureStore(args.data_dir / "common/train.parquet")
    train_loader = AliCCPBatchLoader(
        args.data_dir,
        split="train",
        batch_size=args.batch_size,
        shuffle=True,
        seed=args.seed,
        max_len_per_field=max_len_per_field,
        include_user_id=False,
        common_store=common_train_store,
        global_shuffle=args.global_shuffle,
    )
    val_loader = AliCCPBatchLoader(
        args.data_dir,
        split="validation",
        batch_size=args.batch_size * 2,
        shuffle=False,
        max_len_per_field=max_len_per_field,
        include_user_id=True,
        common_store=common_train_store,
    )

    if args.model == "lr":
        model = LogisticRegressionCTR(vocab_sizes, init_bias=init_bias)
    else:
        model = DeepFMCTR(vocab_sizes, embed_dim=args.embed_dim, dropout=args.dropout, init_bias=init_bias)
    model = model.to(device)
    params = count_parameters(model)
    run_name = args.run_name or args.model
    print(f"Model={run_name} on {device} | params={params['total']:,}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    ckpt_dir = args.artifact_dir / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / "best.pt"

    best_val_auc = -1.0
    best_epoch = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        tr_stats = train_one_epoch_ctr(
            model, train_loader, optimizer, device, epoch=epoch, use_bf16=args.use_bf16
        )
        va_report = evaluate_ctr_model(
            model, val_loader, device, user_train_stats=None, use_bf16=args.use_bf16
        )
        va_overall = va_report["overall"]
        print(
            f"Epoch {epoch} done | train_loss={tr_stats['train_loss']:.5f} ({tr_stats['elapsed_seconds']:.1f}s) | "
            f"val_auc={_format_metric(va_overall['auc'])} val_gauc={_format_metric(va_overall['gauc'])} "
            f"val_logloss={_format_metric(va_overall['logloss'])} val_pcoc={_format_metric(va_overall['pcoc'], 4)}",
            flush=True,
        )
        history.append({"train": tr_stats, "validation": va_report})
        if va_overall["auc"] is not None and va_overall["auc"] > best_val_auc:
            best_val_auc = va_overall["auc"]
            best_epoch = epoch
            torch.save(model.state_dict(), best_ckpt)

    # 加载验证集最优模型并在官方 test 集上做最终一次性评估（含冷启动/低活/高活分群）
    print(f"Evaluating best checkpoint (epoch {best_epoch}) on test split ...", flush=True)
    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    test_loader = AliCCPBatchLoader(
        args.data_dir,
        split="test",
        batch_size=args.batch_size * 2,
        shuffle=False,
        max_len_per_field=max_len_per_field,
        include_user_id=True,
    )
    test_report = evaluate_ctr_model(
        model,
        test_loader,
        device,
        user_train_stats=user_train_stats,
        high_activity_threshold=50,
        use_bf16=args.use_bf16,
    )
    te_o = test_report["overall"]
    print(
        f"Test Overall | auc={_format_metric(te_o['auc'])} gauc={_format_metric(te_o['gauc'])} "
        f"logloss={_format_metric(te_o['logloss'])} pcoc={_format_metric(te_o['pcoc'], 4)}",
        flush=True,
    )

    summary = {
        "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        "model_name": run_name,
        "protocol_sha256": meta["protocol_sha256"],
        "seed": args.seed,
        "device": str(device),
        "params": params,
        "hyperparams": {
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "epochs": args.epochs,
            "embed_dim": args.embed_dim if args.model == "deepfm" else 1,
            "dropout": args.dropout if args.model == "deepfm" else 0.0,
            "max_hist_len": args.max_hist_len if args.max_hist_len and args.max_hist_len > 0 else None,
            "global_shuffle": args.global_shuffle,
            "init_bias": round(init_bias, 5),
            "use_bf16": args.use_bf16,
        },
        "best_epoch": best_epoch,
        "history": history,
        "test": test_report,
    }
    args.report_dir.mkdir(parents=True, exist_ok=True)
    save_json(args.report_dir / f"{run_name}.json", summary)
    (args.report_dir / f"{run_name}.md").write_text(render_ctr_markdown(summary), encoding="utf-8")
    print(f"Report saved to {args.report_dir / f'{run_name}.md'}", flush=True)


if __name__ == "__main__":
    main()
