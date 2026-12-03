"""精排基础算子层：多值特征带权与 PAD=0 Mask 池化 + 多域统一 Embedding。"""

import torch
from torch import nn

from src.data.ali_ccp import FIELD_IDS


def weighted_masked_pooling(
    embeddings: torch.Tensor,
    weights: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    """【20% 算法灵魂 · 手撕算子 ①】多值特征带权 & PAD=0 Mask 池化（weighted_mean_abs_sum）。

    数学定义：
        v_b = sum_l (m_{b,l} * w_{b,l} * e_{b,l}) / sum_l (m_{b,l} * |w_{b,l}|)

    边界要求：
        1. 必须严格用 `mask` 屏蔽 PAD 位置（不能假设 PAD 处的 `weights` 或 `embeddings` 一定为 0）；
        2. 分母为有效条目的**权重绝对值之和** sum_l (m_{b,l} * |w_{b,l}|)，支持负权重不抵消；
        3. 若某条样本分母 <= eps（例如全 PAD 或所有有效权重均为 0），对应行输出全 0 向量，
           且不得产生 NaN / Inf（反向传播梯度也必须有限）。

    Args:
        embeddings: FloatTensor, shape [B, L, D]
        weights:    FloatTensor, shape [B, L]
        mask:       BoolTensor (或 0/1 Tensor), shape [B, L]，True/1 表示有效位置，False/0 表示 PAD
        eps:        防止除零的小常数

    Returns:
        pooled:     FloatTensor, shape [B, D]
    """
    # TODO(手撕算子 ①): 请在此补全 6~12 行 PyTorch 向量化实现，完成后运行 tests/test_layers.py 验收！
    # 提示：
    #   1. 将 mask 转为与 weights 同 dtype 的浮点张量，计算 masked_weights = weights * mask_f
    #   2. 分子：对 L 维做加权求和（注意给 masked_weights 扩维 [B, L, 1] 与 embeddings [B, L, D] 相乘）
    #   3. 分母：对 masked_weights.abs() 在 L 维求和并 keepdim=True 得到 [B, 1]
    #   4. 防除零：用 denom > eps 判断安全除数（例如 safe_denom = torch.where(denom > eps, denom, torch.ones_like(denom))），
    #      再对 denom <= eps 的样本输出置 0（避免 0/0 产生 NaN 梯度！）
    mask_f = mask.to(dtype=weights.dtype)  # [B, L]
    masked_weights = weights * mask_f  # [B, L]
    numerator = torch.sum(masked_weights.unsqueeze(-1) * embeddings, dim=1)
    denominator = torch.sum(masked_weights.abs(), dim=1, keepdim=True)  # [B, 1]
    safe_denominator = torch.where(denominator > eps, denominator, torch.ones_like(denominator))
    pooled = numerator / safe_denominator  # [B, D]
    pooled = torch.where(denominator > eps, pooled, torch.zeros_like(pooled))
    return pooled


class MultiFieldEmbedding(nn.Module):
    """23 特征域独立 Embedding + 统一带权 Mask 池化，输出 [B, num_fields, embed_dim]。"""

    def __init__(
        self,
        vocab_sizes: dict[str, int],
        embed_dim: int,
        field_ids: tuple[str, ...] = FIELD_IDS,
        init_std: float = 1e-2,
    ):
        super().__init__()
        self.field_ids = tuple(field_ids)
        self.embed_dim = embed_dim
        self.init_std = init_std
        self.embeddings = nn.ModuleDict(
            {
                fid: nn.Embedding(vocab_sizes[fid], embed_dim, padding_idx=0)
                for fid in self.field_ids
            }
        )
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        # 推荐系统工业标准：统一使用小标准差正态初始化（与词表大小解耦，避免大小词表方差失衡数万倍）
        for emb in self.embeddings.values():
            nn.init.normal_(emb.weight[1:], mean=0.0, std=self.init_std)
            with torch.no_grad():
                emb.weight[0].zero_()

    def forward(
        self,
        fields: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        pooled_list = []
        for fid in self.field_ids:
            ids, vals, mask = fields[fid]
            emb = self.embeddings[fid](ids)  # [B, L, D]
            pooled = weighted_masked_pooling(emb, vals, mask)  # [B, D]
            pooled_list.append(pooled)
        return torch.stack(pooled_list, dim=1)  # [B, F, D]
