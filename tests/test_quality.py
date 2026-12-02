"""Attribute error and the feature-statistics FID proxy."""

from __future__ import annotations

import pytest
import torch

from att2mface.metrics.quality import attr_l2, fid_proxy_stats


def test_attr_l2_is_zero_for_matching_attributes():
    a = torch.tensor([[0.0, 1.0, 1.0]])
    assert attr_l2(a, a) == pytest.approx(0.0)


def test_attr_l2_is_mean_squared_error():
    pred = torch.tensor([[1.0, 0.0]])
    gt = torch.tensor([[0.0, 0.0]])
    assert attr_l2(pred, gt) == pytest.approx(0.5)


def test_fid_proxy_is_zero_for_identical_image_sets():
    torch.manual_seed(0)
    imgs = torch.rand(16, 3, 8, 8) * 2 - 1
    assert fid_proxy_stats(imgs, imgs) == pytest.approx(0.0, abs=1e-5)


def test_fid_proxy_grows_when_colour_statistics_shift():
    torch.manual_seed(0)
    real = torch.rand(16, 3, 8, 8) * 2 - 1
    shifted = (real * 0.2 + 0.8).clamp(-1, 1)
    assert fid_proxy_stats(real, shifted) > fid_proxy_stats(real, real)
