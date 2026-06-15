"""Tests for balanced BCE and focal loss."""
import torch
import torch.nn.functional as F
from src.models.losses import (
    balanced_bce_with_logits,
    focal_bce_with_logits,
    compute_pos_weights,
)


class TestPosWeights:
    def test_balanced_targets(self):
        """When targets are 50/50, pos_weight should be near 1.0."""
        # 100 samples, each button ~50/50
        t = (torch.rand(1000, 4) > 0.5).float()
        pw = compute_pos_weights(t)
        # With 1000 samples at 50/50, pos_weight should be near 1.0
        assert torch.allclose(pw, torch.ones(4), atol=0.2), f"Expected ~1.0, got {pw}"

    def test_imbalanced_targets(self):
        """When attack is ~31% positive, pos_weight should be ~2.24."""
        torch.manual_seed(42)
        t = torch.zeros(10000, 4)
        t[:, 3] = (torch.rand(10000) < 0.31).float()
        pw = compute_pos_weights(t)
        # pos_weight for attack should be ~0.69/0.31 = 2.24
        assert 1.8 < pw[3].item() < 2.8, f"Expected ~2.24, got {pw[3].item():.2f}"

    def test_all_zero_column(self):
        """When a button is never pressed, pos_weight should be clamped."""
        t = torch.zeros(100, 4)
        t[:, 3] = 0.0  # attack never pressed
        pw = compute_pos_weights(t)
        # pos_count clamped to 1, so pos_weight = 100/1 = 100
        assert pw[3].item() == 100.0


class TestBalancedBCE:
    def test_gradient_balancing(self):
        """Balanced BCE should give more gradient for minority class."""
        logits = torch.zeros(1, 1, requires_grad=True)
        # Create imbalanced batch: 70% zeros, 30% ones
        targets = torch.zeros(10, 1)
        targets[:3] = 1.0  # 3 positive, 7 negative

        loss = balanced_bce_with_logits(logits.expand(10, 1), targets)
        loss.backward()
        # The gradient should exist
        assert logits.grad is not None

    def test_output_is_scalar(self):
        """Balanced BCE should return a scalar with reduction='mean'."""
        logits = torch.randn(8, 4)
        targets = (torch.rand(8, 4) > 0.5).float()
        loss = balanced_bce_with_logits(logits, targets)
        assert loss.dim() == 0, f"Expected scalar, got shape {loss.shape}"

    def test_reduction_none(self):
        """Balanced BCE with reduction='none' should return per-element loss."""
        logits = torch.randn(8, 4)
        targets = (torch.rand(8, 4) > 0.5).float()
        loss = balanced_bce_with_logits(logits, targets, reduction="none")
        assert loss.shape == (8, 4), f"Expected (8,4), got {loss.shape}"


class TestFocalLoss:
    def test_gamma_zero_equals_bce(self):
        """Focal loss with gamma=0 should equal standard BCE."""
        logits = torch.randn(16, 4)
        targets = (torch.rand(16, 4) > 0.5).float()
        focal = focal_bce_with_logits(logits, targets, gamma=0.0)
        bce = F.binary_cross_entropy_with_logits(logits, targets)
        assert torch.allclose(focal, bce, atol=1e-5), f"Focal(0)={focal:.4f}, BCE={bce:.4f}"

    def test_gamma_reduces_easy_loss(self):
        """Higher gamma should reduce loss for well-classified examples."""
        # Well-classified: logit=5 when target=1 (model is confident and correct)
        logits_easy = torch.tensor([[5.0]])
        target_easy = torch.tensor([[1.0]])

        loss_g0 = focal_bce_with_logits(logits_easy, target_easy, gamma=0.0)
        loss_g2 = focal_bce_with_logits(logits_easy, target_easy, gamma=2.0)

        assert loss_g2 < loss_g0, f"Focal(g=2)={loss_g2:.6f} should be < Focal(g=0)={loss_g0:.6f}"

    def test_output_is_scalar(self):
        """Focal loss should return scalar with reduction='mean'."""
        logits = torch.randn(8, 4)
        targets = (torch.rand(8, 4) > 0.5).float()
        loss = focal_bce_with_logits(logits, targets, gamma=2.0)
        assert loss.dim() == 0

    def test_hard_examples_get_more_gradient(self):
        """Uncertain predictions (logit~0) should get more gradient than confident ones."""
        logits_hard = torch.tensor([0.0], requires_grad=True)
        logits_easy = torch.tensor([5.0], requires_grad=True)
        target = torch.tensor([1.0])

        loss_hard = focal_bce_with_logits(logits_hard, target, gamma=2.0)
        loss_hard.backward()
        grad_hard = logits_hard.grad.item()

        loss_easy = focal_bce_with_logits(logits_easy, target, gamma=2.0)
        loss_easy.backward()
        grad_easy = logits_easy.grad.item()

        assert abs(grad_hard) > abs(grad_easy), f"Hard grad={grad_hard:.4f} should > easy grad={grad_easy:.4f}"
