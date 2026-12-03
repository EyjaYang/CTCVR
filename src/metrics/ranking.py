"""四维工业精排评估底座：AUC（含并列 Tie 处理）、GAUC、LogLoss、PCOC 与高低活用户分群评估。"""

from collections import defaultdict
import math
from typing import Sequence

import numpy as np


def compute_auc(y_true: Sequence[int] | np.ndarray, y_score: Sequence[float] | np.ndarray) -> float | None:
    """【20% 算法灵魂 · 手撕算子 ⑥-A】O(N log N) 排序秩次法计算 AUC（必须正确处理并列分数 Tie）。

    数学定义（Mann-Whitney U / 排序秩次等价式）：
        将样本按 y_score 升序排列，赋予 1-based 排位 1..N；
        若若干样本的 y_score 完全相等（Tie），则该组样本共享它们的平均排位 (start_rank + end_rank) / 2。
        AUC = (sum_{i: y_i == 1} rank_i - P * (P + 1) / 2) / (P * N)
        其中 P 为正例数（y == 1），N 为负例数（y == 0）。

    边界要求：
        - 若输入为空、或 P == 0、或 N == 0（单一类别），返回 None（严禁伪造 0.5 或抛异常中断分群评估）；
        - 必须纯手写排序秩次逻辑，不得直接调 sklearn.metrics.roc_auc_score。
    """
    # TODO(手撕算子 ⑥-A): 请在此补全 15~25 行实现，完成后运行 tests/test_metrics.py 验收！
    # 提示：
    #   1. 转为 1D numpy 数组 y = np.asarray(y_true), s = np.asarray(y_score, dtype=np.float64)
    #   2. 统计 pos = int(np.sum(y == 1)), neg = len(y) - pos；若 pos == 0 或 neg == 0 返回 None
    #   3. order = np.argsort(s, kind="mergesort") 得到升序下标，s_sorted = s[order], y_sorted = y[order]
    #   4. 遍历连续相等的分数段 [i, j)（0-based）：
    #      该段 1-based 平均秩 avg_rank = (i + 1 + j) / 2.0，
    #      若该段内有 k 个正例，则正例秩和累加 k * avg_rank
    #   5. 返回 float((pos_rank_sum - pos * (pos + 1) / 2.0) / (pos * neg))
    y = np.asarray(y_true)
    s = np.asarray(y_score, dtype=np.float64)
    pos = int(np.sum(y == 1))
    neg = len(y) - pos
    if pos == 0 or neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    pos_rank_sum = 0.0
    num_pos = 1 if y_sorted[0] == 1 else 0
    i_start = 0
    i = 1
    while i < len(s_sorted):
        if s_sorted[i] != s_sorted[i - 1]:
            pos_rank_sum += (i_start + 1 + i) * num_pos / 2.0
            num_pos = 0
            i_start = i
        if y_sorted[i] == 1:
            num_pos += 1
        
        i += 1
    pos_rank_sum += (i_start + 1 + i) * num_pos / 2.0
    return float((pos_rank_sum - pos * (pos + 1) / 2.0) / (pos * neg))


def compute_gauc(
    y_true: Sequence[int] | np.ndarray,
    y_score: Sequence[float] | np.ndarray,
    user_ids: Sequence[str | None],
) -> dict[str, float | int | None]:
    """【20% 算法灵魂 · 手撕算子 ⑥-B】按用户 101 分组加权 AUC（权重口径：单用户曝光数）。

    计算规范（严格对齐 AGENTS.md 4.3）：
        1. 按 user_id 将样本索引分组；`user_id is None`（或空字符串）的样本自动剔除，不参与分组；
        2. 对每个具备有效 user_id 的用户，调用 `compute_auc` 计算单用户 AUC；
        3. 若该用户组内只有单一标签（`compute_auc` 返回 None），自动剔除；
        4. 对所有有效用户按其曝光数 n_u 加权平均：GAUC = sum(n_u * auc_u) / sum(n_u)；
        5. 必须同时返回有效用户覆盖率与有效样本覆盖率，避免“少数用户代表全局”的指标失真。

    Returns:
        {
            "gauc": float | None,          # 无有效用户时为 None
            "valid_users": int,            # 参与计算的唯一用户数
            "total_users": int,            # 非空 user_id 的唯一用户总数
            "valid_user_ratio": float,     # valid_users / total_users（total_users==0 时为 0.0）
            "valid_samples": int,          # 参与计算的有效曝光总数
            "total_samples": int,          # 输入总曝光数
            "valid_sample_ratio": float,   # valid_samples / total_samples（total_samples==0 时为 0.0）
        }
    """
    # TODO(手撕算子 ⑥-B): 请在此补全 15~22 行实现，完成后运行 tests/test_metrics.py 验收！
    y = np.asarray(y_true)
    s = np.asarray(y_score, dtype=np.float64)
    user_groups = {}
    for idx, uid in enumerate(user_ids):
        if uid is not None and uid != "":
            if uid not in user_groups:
                user_groups[uid] = [[], []]
            user_groups[uid][0].append(y[idx])
            user_groups[uid][1].append(s[idx])
    total_users = len(user_groups)
    total_samples = len(y)
    valid_samples = 0
    valid_users = 0
    gauc = 0.0
    for uid, (y_group, s_group) in user_groups.items():
        auc = compute_auc(y_group, s_group)
        if auc is not None:
            valid_users += 1
            valid_samples += len(y_group)
            gauc += len(y_group) * auc
    gauc = gauc / valid_samples if valid_samples > 0 else None
    return {
        "gauc": gauc,
        "valid_users": valid_users,
        "total_users": total_users,
        "valid_user_ratio": valid_users / total_users if total_users > 0 else 0.0,
        "valid_samples": valid_samples,
        "total_samples": total_samples,
        "valid_sample_ratio": valid_samples / total_samples if total_samples > 0 else 0.0
    }

    



def compute_pcoc(y_true: Sequence[int] | np.ndarray, y_score: Sequence[float] | np.ndarray) -> float | None:
    """【20% 算法灵魂 · 手撕算子 ⑥-C】预估校准度 PCOC（Predicted Click Over Click）。

    数学定义：
        PCOC = sum(y_score) / sum(y_true)   （理想值为 1.0）
    边界要求：
        - 若输入为空或真实正例总和 == 0，返回 None。
    """
    # TODO(手撕算子 ⑥-C): 请在此补全 4~8 行实现，完成后运行 tests/test_metrics.py 验收！
    y_score = np.asarray(y_score, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64)
    total_true = np.sum(y_true == 1)
    if total_true == 0:
        return None
    return float(np.sum(y_score) / total_true)
    


# ==============================================================================
# 以下为 80% 工程评估胶水（LogLoss、四维汇总与冷启动/低活 vs 高活分群评估）
# ==============================================================================

def compute_logloss(
    y_true: Sequence[int] | np.ndarray,
    y_score: Sequence[float] | np.ndarray,
    eps: float = 1e-7,
) -> float | None:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_score, dtype=np.float64)
    if len(y) == 0:
        return None
    p_clipped = np.clip(p, eps, 1.0 - eps)
    loss = -(y * np.log(p_clipped) + (1.0 - y) * np.log(1.0 - p_clipped))
    val = float(np.mean(loss))
    return val if math.isfinite(val) else None


def evaluate_binary_predictions(
    y_true: Sequence[int] | np.ndarray,
    y_score: Sequence[float] | np.ndarray,
    user_ids: Sequence[str | None] | None = None,
    user_train_stats: dict[str, dict[str, int]] | None = None,
    high_activity_threshold: int = 50,
) -> dict:
    """统一输出四维工业评估指标（AUC / GAUC / LogLoss / PCOC）及冷启动/低活 vs 高活分群表。

    分群口径（基于 user_train_stats 中用户在 train 集的曝光次数）：
        - cold_start: 缺 user_id 或在 train 集曝光数 == 0（测试集纯冷启动新用户 / 验证集全部用户）
        - low_active: 1 <= train_exposures < high_activity_threshold
        - high_active: train_exposures >= high_activity_threshold
    """
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_score, dtype=np.float64)

    def _pack(sub_y: np.ndarray, sub_p: np.ndarray, sub_u: list[str | None] | None) -> dict:
        out = {
            "samples": int(len(sub_y)),
            "positives": int(np.sum(sub_y == 1)),
            "positive_rate": float(np.mean(sub_y)) if len(sub_y) else None,
            "auc": compute_auc(sub_y, sub_p),
            "logloss": compute_logloss(sub_y, sub_p),
            "pcoc": compute_pcoc(sub_y, sub_p),
        }
        if sub_u is not None:
            out["gauc_detail"] = compute_gauc(sub_y, sub_p, sub_u)
            out["gauc"] = out["gauc_detail"]["gauc"]
        return out

    uid_list = list(user_ids) if user_ids is not None else None
    report = {"overall": _pack(y, p, uid_list)}

    if uid_list is not None and user_train_stats is not None:
        buckets: dict[str, list[int]] = defaultdict(list)
        for idx, uid in enumerate(uid_list):
            if not uid or uid not in user_train_stats:
                buckets["cold_start"].append(idx)
            else:
                exp_cnt = int(user_train_stats[uid].get("exposures", 0))
                if exp_cnt == 0:
                    buckets["cold_start"].append(idx)
                elif exp_cnt < high_activity_threshold:
                    buckets["low_active"].append(idx)
                else:
                    buckets["high_active"].append(idx)

        subgroups = {}
        for group_name in ("cold_start", "low_active", "high_active"):
            idxs = buckets.get(group_name, [])
            if not idxs:
                subgroups[group_name] = {"samples": 0, "positives": 0, "auc": None, "gauc": None, "logloss": None, "pcoc": None}
                continue
            idx_arr = np.asarray(idxs, dtype=np.int64)
            sub_u = [uid_list[i] for i in idxs]
            subgroups[group_name] = _pack(y[idx_arr], p[idx_arr], sub_u)
        report["subgroups"] = subgroups

    return report
