"""算子 ②（FMInteraction）与 W1 基线（LR / DeepFM）健全性及小批次过拟合单元测试。"""

import unittest

try:
    import torch
    from torch import nn
    from src.models.baselines import DeepFMCTR, FMInteraction, LogisticRegressionCTR
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def _make_tiny_batch(vocab_sizes: dict[str, int], field_ids: tuple[str, ...], batch_size: int = 16):
    gen = torch.Generator().manual_seed(7)
    fields = {}
    for fid in field_ids:
        v = vocab_sizes[fid]
        if fid == "109_14":
            ids = torch.randint(1, v, (batch_size, 4), generator=gen)
            ids[:, 3] = 0
            vals = torch.rand((batch_size, 4), generator=gen)
            vals[:, 3] = 0.0
            mask = torch.tensor([[True, True, True, False]] * batch_size)
        else:
            ids = torch.randint(1, v, (batch_size, 1), generator=gen)
            vals = torch.ones((batch_size, 1), dtype=torch.float32)
            mask = torch.ones((batch_size, 1), dtype=torch.bool)
        fields[fid] = (ids, vals, mask)
    labels = torch.tensor([0.0, 1.0] * (batch_size // 2), dtype=torch.float32)
    return fields, labels


@unittest.skipUnless(HAS_TORCH, "torch required")
class BaselinesAndFMTests(unittest.TestCase):
    def test_fm_interaction_matches_brute_force_pairwise_dot_products(self):
        torch.manual_seed(123)
        x = torch.randn(5, 7, 8, requires_grad=True)  # [B=5, F=7, D=8]
        fm = FMInteraction()
        fast_out = fm(x)

        # 暴力 O(F^2 * D) 双重循环作为 Ground Truth
        brute_out = torch.zeros(5)
        for i in range(7):
            for j in range(i + 1, 7):
                brute_out = brute_out + (x[:, i, :] * x[:, j, :]).sum(dim=-1)

        self.assertEqual(fast_out.shape, (5,))
        torch.testing.assert_close(fast_out, brute_out, atol=1e-5, rtol=1e-5)

        # 反向传播梯度检查
        fast_out.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all().item())

    def test_lr_sanity_and_overfit_tiny_batch(self):
        field_ids = ("101", "109_14", "205", "206")
        vocab_sizes = {"101": 50, "109_14": 60, "205": 80, "206": 30}
        fields, labels = _make_tiny_batch(vocab_sizes, field_ids, batch_size=16)

        torch.manual_seed(0)
        model = LogisticRegressionCTR(vocab_sizes, field_ids=field_ids)
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-2)
        criterion = nn.BCEWithLogitsLoss()

        init_loss = float(criterion(model(fields), labels).item())
        for _ in range(120):
            optimizer.zero_grad()
            loss = criterion(model(fields), labels)
            loss.backward()
            optimizer.step()
        final_loss = float(criterion(model(fields), labels).item())

        self.assertTrue(torch.isfinite(torch.tensor(final_loss)).item())
        self.assertLess(final_loss, init_loss * 0.25)

    def test_deepfm_sanity_and_overfit_tiny_batch(self):
        field_ids = ("101", "109_14", "205", "206")
        vocab_sizes = {"101": 50, "109_14": 60, "205": 80, "206": 30}
        fields, labels = _make_tiny_batch(vocab_sizes, field_ids, batch_size=16)

        torch.manual_seed(0)
        model = DeepFMCTR(vocab_sizes, embed_dim=8, mlp_dims=(32, 16), dropout=0.0, field_ids=field_ids)
        optimizer = torch.optim.Adam(model.parameters(), lr=2e-2)
        criterion = nn.BCEWithLogitsLoss()

        init_loss = float(criterion(model(fields), labels).item())
        for _ in range(120):
            optimizer.zero_grad()
            loss = criterion(model(fields), labels)
            loss.backward()
            optimizer.step()
        final_loss = float(criterion(model(fields), labels).item())

        self.assertTrue(torch.isfinite(torch.tensor(final_loss)).item())
        self.assertLess(final_loss, init_loss * 0.15)


if __name__ == "__main__":
    unittest.main()
