"""Tests for the guess-time ideas: ensemble, logit adjustment, vote blend."""
import numpy as np
import pytest
import torch

from boxes.combine import adjust_scores, blend, choose_for_head, ensemble_scores, type_prior, vote_shares
from boxes.network import make_network


def test_tau_zero_changes_nothing_and_a_bigger_tau_pushes_common_types_down():
    Y = torch.tensor([[1.0, 0.0]] * 9 + [[0.0, 1.0]])            # type 0 is common (90%), type 1 is rare (10%)
    prior = type_prior(Y)
    scores = torch.tensor([[1.0, 1.0]])
    assert torch.equal(adjust_scores(scores, prior, 0.0), scores)
    adjusted = adjust_scores(scores, prior, 1.0)
    assert adjusted[0, 1] > adjusted[0, 0]                         # the rare type now wins the tie


def test_ensemble_of_one_network_is_that_network_and_of_two_is_the_mean():
    X = torch.randn(4, 6)
    a, b = make_network(6, 3, 2, seed=0), make_network(6, 3, 2, seed=1)
    only_a = ensemble_scores([a], X)
    assert torch.allclose(only_a[0], a.eval()(X)[0].detach())
    both = ensemble_scores([a, b], X)
    assert torch.allclose(both[0], (a.eval()(X)[0] + b.eval()(X)[0]).detach() / 2, atol=1e-6)


def test_vote_shares_are_the_share_of_the_nearest_rows_with_each_type():
    library = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    Y = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    shares = vote_shares(np.array([[1.0, 0.0]], dtype=np.float32), library, Y, k=2)   # nearest: rows 0 and 1
    assert shares.tolist() == [[1.0, 0.0]]
    shares = vote_shares(np.array([[0.0, 1.0]], dtype=np.float32), library, Y, k=2)   # nearest: rows 2 and 3
    assert shares.tolist() == [[0.5, 1.0]]


def test_blend_alpha_zero_is_the_network_and_alpha_one_is_the_vote():
    scores = torch.tensor([[2.0, -2.0]])
    shares = torch.tensor([[0.2, 0.8]])
    assert torch.allclose(blend(scores, shares, 0.0), torch.sigmoid(scores))
    assert torch.allclose(blend(scores, shares, 1.0), shares)


def test_choose_for_head_picks_the_best_setting_on_validation():
    # A network that always prefers the common type 0, while the truth is half type 1: the vote knows better.
    Y_val = torch.tensor([[1.0, 0.0], [0.0, 1.0]] * 10)
    scores = torch.tensor([[2.0, 0.0]] * 20)                      # always says type 0
    shares = Y_val.clone()                                         # a perfect vote
    prior = torch.tensor([0.5, 0.5])
    tau, alpha, tries = choose_for_head(scores, shares, prior, Y_val)
    assert alpha > 0 and len(tries) == 5 * 4
    best = max(tries, key=lambda t: t["criterion"])
    assert best["hit_rate"] > 0.9
