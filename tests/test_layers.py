"""算子 ①（weighted_masked_pooling）单元测试脚手架。"""

import unittest

try:
    import torch
    from src.models.layers import MultiFieldEmbedding, weighted_masked_pooling
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch not installed in current interpreter")
class WeightedMaskedPoolingTests(unittest.TestCase):
    def test_exact_weighted_mean_ignores_dirty_pad_values(self):
        # 对应之前的真实练习：有效权重 [1.38, 0.69]，PAD 位故意填入极大脏权重 999.0 检验是否严格屏蔽
        emb = torch.tensor(
            [
                [[1.0, 2.0], [4.0, -2.0], [100.0, 100.0], [-50.0, 50.0]],
                [[3.0, 6.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
            ],
            dtype=torch.float32,
        )
        weights = torch.tensor(
            [[1.38, 0.69, 999.0, 888.0], [2.5, 0.0, 0.0, 0.0]],
            dtype=torch.float32,
        )
        mask = torch.tensor(
            [[True, True, False, False], [True, False, False, False]],
            dtype=torch.bool,
        )
        out = weighted_masked_pooling(emb, weights, mask)
        expected_0 = (1.38 * emb[0, 0] + 0.69 * emb[0, 1]) / (1.38 + 0.69)
        expected_1 = emb[1, 0]
        self.assertEqual(out.shape, (2, 2))
        torch.testing.assert_close(out[0], expected_0, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(out[1], expected_1, atol=1e-6, rtol=1e-6)

    def test_negative_weights_use_abs_sum_denominator(self):
        emb = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]], dtype=torch.float32)
        weights = torch.tensor([[2.0, -1.0]], dtype=torch.float32)
        mask = torch.tensor([[True, True]], dtype=torch.bool)
        out = weighted_masked_pooling(emb, weights, mask)
        # 分子: 2*[1,2] + (-1)*[3,4] = [-1, 0]; 分母: |2| + |-1| = 3
        expected = torch.tensor([[-1.0 / 3.0, 0.0]], dtype=torch.float32)
        torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)

    def test_zero_denominator_and_all_pad_produce_zero_without_nan_grad(self):
        emb = torch.tensor(
            [[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]],
            dtype=torch.float32,
            requires_grad=True,
        )
        weights = torch.tensor([[0.0, 0.0], [1.0, 2.0]], dtype=torch.float32)
        mask = torch.tensor([[True, True], [False, False]], dtype=torch.bool)
        out = weighted_masked_pooling(emb, weights, mask)
        torch.testing.assert_close(out, torch.zeros((2, 2)), atol=1e-6, rtol=1e-6)
        out.sum().backward()
        self.assertTrue(torch.isfinite(emb.grad).all().item())
        torch.testing.assert_close(emb.grad, torch.zeros_like(emb), atol=1e-6, rtol=1e-6)

    def test_pad_positions_receive_zero_gradient(self):
        emb = torch.randn(2, 3, 4, requires_grad=True)
        weights = torch.tensor([[1.0, 2.0, 5.0], [0.5, 1.5, 3.0]], dtype=torch.float32)
        mask = torch.tensor([[True, True, False], [True, False, False]], dtype=torch.bool)
        out = weighted_masked_pooling(emb, weights, mask)
        out.sum().backward()
        self.assertTrue(torch.isfinite(emb.grad).all().item())
        # PAD 位置梯度必须严格为 0
        torch.testing.assert_close(emb.grad[0, 2], torch.zeros(4))
        torch.testing.assert_close(emb.grad[1, 1], torch.zeros(4))
        torch.testing.assert_close(emb.grad[1, 2], torch.zeros(4))
        # 有效位置梯度非零
        self.assertGreater(emb.grad[0, 0].abs().sum().item(), 0.0)

    def test_multi_field_embedding_output_shape(self):
        vocab_sizes = {"101": 10, "109_14": 20}
        layer = MultiFieldEmbedding(vocab_sizes, embed_dim=8, field_ids=("101", "109_14"))
        fields = {
            "101": (
                torch.tensor([[3], [2]], dtype=torch.long),
                torch.tensor([[1.0], [1.0]], dtype=torch.float32),
                torch.tensor([[True], [True]], dtype=torch.bool),
            ),
            "109_14": (
                torch.tensor([[4, 5, 0], [6, 0, 0]], dtype=torch.long),
                torch.tensor([[1.2, 0.8, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float32),
                torch.tensor([[True, True, False], [True, False, False]], dtype=torch.bool),
            ),
        }
        out = layer(fields)
        self.assertEqual(out.shape, (2, 2, 8))
        self.assertTrue(torch.isfinite(out).all().item())


if __name__ == "__main__":
    unittest.main()
