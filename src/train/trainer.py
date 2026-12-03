"""通用单任务 CTR 训练与四维评估引擎（支持 GPU 加速、后台预取、Sanity Check 与自动落盘）。"""

import json
from pathlib import Path
import queue
import random
import threading
import time
from typing import Iterator

import numpy as np
import torch
from torch import nn

from src.data.dataloader import AliCCPBatchLoader
from src.metrics.ranking import evaluate_binary_predictions


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


def move_batch_to_device(batch: dict, device: torch.device) -> dict:
    non_blocking = device.type == "cuda"
    moved_fields = {
        fid: (
            ids.to(device, non_blocking=non_blocking),
            vals.to(device, non_blocking=non_blocking),
            mask.to(device, non_blocking=non_blocking),
        )
        for fid, (ids, vals, mask) in batch["fields"].items()
    }
    out = {
        "click": batch["click"].to(device, non_blocking=non_blocking),
        "conversion": batch["conversion"].to(device, non_blocking=non_blocking),
        "fields": moved_fields,
    }
    if "user_id_raw" in batch:
        out["user_id_raw"] = batch["user_id_raw"]
    return out


def prefetch_batches(loader: AliCCPBatchLoader, max_queue: int = 3) -> Iterator[dict]:
    """轻量后台线程预取，使 CPU NumPy 组装与 GPU 计算流水线重叠。"""
    q: queue.Queue = queue.Queue(maxsize=max_queue)
    sentinel = object()
    error_box: list[BaseException] = []

    def _producer() -> None:
        try:
            for item in loader:
                q.put(item)
        except BaseException as exc:
            error_box.append(exc)
        finally:
            q.put(sentinel)

    thread = threading.Thread(target=_producer, daemon=True)
    thread.start()
    while True:
        item = q.get()
        if item is sentinel:
            break
        yield item
    thread.join()
    if error_box:
        raise error_box[0]


@torch.no_grad()
def evaluate_ctr_model(
    model: nn.Module,
    loader: AliCCPBatchLoader,
    device: torch.device,
    user_train_stats: dict[str, dict[str, int]] | None = None,
    high_activity_threshold: int = 50,
    use_bf16: bool = False,
) -> dict:
    """在验证集或测试集上完整推理并计算四维指标（AUC / GAUC / LogLoss / PCOC）与高低活分群。"""
    model.eval()
    t0 = time.monotonic()
    y_chunks: list[np.ndarray] = []
    p_chunks: list[np.ndarray] = []
    user_ids: list[str | None] = []

    amp_enabled = use_bf16 and device.type == "cuda"
    for batch in prefetch_batches(loader):
        moved = move_batch_to_device(batch, device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            logits = model(moved["fields"])
        probs = torch.sigmoid(logits.float()).cpu().numpy()
        y_chunks.append(batch["click"].numpy().astype(np.int64, copy=False))
        p_chunks.append(probs.astype(np.float64, copy=False))
        if "user_id_raw" in batch:
            user_ids.extend(batch["user_id_raw"])

    y_all = np.concatenate(y_chunks) if y_chunks else np.empty(0, dtype=np.int64)
    p_all = np.concatenate(p_chunks) if p_chunks else np.empty(0, dtype=np.float64)
    infer_sec = time.monotonic() - t0

    report = evaluate_binary_predictions(
        y_all,
        p_all,
        user_ids=user_ids if user_ids else None,
        user_train_stats=user_train_stats,
        high_activity_threshold=high_activity_threshold,
    )
    report["inference_seconds"] = round(infer_sec, 2)
    report["inference_samples_per_sec"] = round(len(y_all) / infer_sec, 1) if infer_sec > 0 else 0.0
    return report


def train_one_epoch_ctr(
    model: nn.Module,
    loader: AliCCPBatchLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    grad_clip_norm: float | None = 5.0,
    use_bf16: bool = False,
    log_every: int = 200,
) -> dict:
    """单任务 CTR 训练 1 个 epoch，实时监控 Loss 有限性与吞吐率。"""
    model.train()
    loader.set_epoch(epoch)
    criterion = nn.BCEWithLogitsLoss()
    amp_enabled = use_bf16 and device.type == "cuda"

    t0 = time.monotonic()
    total_loss = 0.0
    total_samples = 0
    steps = 0

    for batch in prefetch_batches(loader):
        moved = move_batch_to_device(batch, device)
        labels = moved["click"]
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            logits = model(moved["fields"])
            loss = criterion(logits.float(), labels.float())

        if not torch.isfinite(loss).item():
            raise RuntimeError(f"Non-finite training loss detected at epoch={epoch}, step={steps}: {loss.item()}")

        loss.backward()
        if grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        optimizer.step()

        bsz = int(labels.numel())
        total_loss += float(loss.item()) * bsz
        total_samples += bsz
        steps += 1
        if log_every > 0 and steps % log_every == 0:
            elapsed = time.monotonic() - t0
            print(
                f"  [epoch {epoch} | step {steps:4d}] avg_loss={total_loss / total_samples:.5f}, "
                f"speed={total_samples / elapsed:,.0f} samples/s",
                flush=True,
            )

    elapsed = time.monotonic() - t0
    return {
        "epoch": epoch,
        "steps": steps,
        "samples": total_samples,
        "train_loss": total_loss / total_samples if total_samples else None,
        "elapsed_seconds": round(elapsed, 2),
        "samples_per_sec": round(total_samples / elapsed, 1) if elapsed > 0 else 0.0,
    }


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
