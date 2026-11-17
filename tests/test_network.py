"""Tests for the neural network blocks (S5). Run them with:
    python -m pytest tests/test_network.py -v
"""
import numpy as np
import pytest
import torch

from boxes.network import make_network, make_tensors


def _tiny():
    """6 alerts, 2 numbers each. The first number of every row is its own id (0 to 5)."""
    X = np.array([[i, 10 * i] for i in range(6)], dtype=float)
    Y_danger = np.array([[i, 0, 1] for i in range(6)], dtype=float)   # first column = the same id
    Y_law = np.array([[i, 1] for i in range(6)], dtype=float)
    return X, Y_danger, Y_law, [1, 1, 2, 3, 4, 4]


def test_make_tensors_gives_six_float32_tensors_with_the_right_shapes():
    X, Y_danger, Y_law, groups = _tiny()
    t = make_tensors(X, Y_danger, Y_law, groups, validation_share=0.34, seed=0)
    assert set(t) == {"X_train", "Y_danger_train", "Y_law_train", "X_val", "Y_danger_val", "Y_law_val"}
    assert all(isinstance(v, torch.Tensor) and v.dtype == torch.float32 for v in t.values())
    assert t["X_train"].shape[1] == 2 and t["Y_danger_train"].shape[1] == 3 and t["Y_law_train"].shape[1] == 2
    # Every alert goes to exactly one side.
    assert len(t["X_train"]) + len(t["X_val"]) == 6


def test_the_spec_example_puts_rows_3_4_5_in_validation():
    X, Y_danger, Y_law, groups = _tiny()
    t = make_tensors(X, Y_danger, Y_law, groups, validation_share=0.34, seed=0)
    assert sorted(t["X_val"][:, 0].tolist()) == [3.0, 4.0, 5.0]
    assert sorted(t["X_train"][:, 0].tolist()) == [0.0, 1.0, 2.0]


def test_twin_groups_are_never_split_across_the_two_sides():
    # 40 alerts in 10 groups of 4. Whatever the seed, a group must be all in one side.
    n = 40
    X = np.array([[i, 0] for i in range(n)], dtype=float)
    groups = [i // 4 for i in range(n)]
    Y = np.zeros((n, 2))
    for seed in range(5):
        t = make_tensors(X, Y, Y, groups, validation_share=0.3, seed=seed)
        train_groups = {int(i) // 4 for i in t["X_train"][:, 0].tolist()}
        val_groups = {int(i) // 4 for i in t["X_val"][:, 0].tolist()}
        assert train_groups.isdisjoint(val_groups)


def test_the_answers_are_cut_with_the_same_rows_as_x():
    # The id in X's first column must equal the id in the first column of both Y tables.
    X, Y_danger, Y_law, groups = _tiny()
    t = make_tensors(X, Y_danger, Y_law, groups, validation_share=0.34, seed=0)
    for part in ("train", "val"):
        assert t[f"X_{part}"][:, 0].tolist() == t[f"Y_danger_{part}"][:, 0].tolist()
        assert t[f"X_{part}"][:, 0].tolist() == t[f"Y_law_{part}"][:, 0].tolist()


def test_the_same_seed_gives_the_same_split():
    X, Y_danger, Y_law, groups = _tiny()
    first = make_tensors(X, Y_danger, Y_law, groups, 0.34, seed=3)
    second = make_tensors(X, Y_danger, Y_law, groups, 0.34, seed=3)
    assert torch.equal(first["X_val"], second["X_val"])


# ---------------------------------------------------------------------------
# Block 2: make_network.
# ---------------------------------------------------------------------------
def test_make_network_gives_two_score_tables_with_the_right_shapes():
    network = make_network(4, 3, 2, hidden=5)
    danger_scores, law_scores = network(torch.randn(2, 4))     # 2 alerts of 4 numbers
    assert danger_scores.shape == (2, 3)
    assert law_scores.shape == (2, 2)


def test_make_network_has_the_expected_number_of_weights():
    # shared Linear: 768*256 + 256; danger head: 256*18 + 18; law head: 256*32 + 32.
    network = make_network(768, 18, 32, hidden=256)
    expected = (768 * 256 + 256) + (256 * 18 + 18) + (256 * 32 + 32)
    assert sum(p.numel() for p in network.parameters()) == expected == 209714


def test_make_network_same_seed_same_weights_and_another_seed_differs():
    first = make_network(10, 3, 2, seed=0).shared[0].weight
    again = make_network(10, 3, 2, seed=0).shared[0].weight
    other = make_network(10, 3, 2, seed=1).shared[0].weight
    assert torch.equal(first, again)
    assert not torch.equal(first, other)


def test_dropout_acts_only_in_training_mode():
    network = make_network(20, 3, 2, hidden=50, dropout=0.5)
    x = torch.randn(8, 20)
    network.train()
    assert not torch.equal(network(x)[0], network(x)[0])    # random switching off: two runs differ
    network.eval()
    assert torch.equal(network(x)[0], network(x)[0])        # dropout off: two runs are the same


def test_the_shared_layer_is_used_by_both_heads():
    # A loss built ONLY from the law scores must still reach the shared weights.
    # That is the multi-task idea: what the law head needs also shapes the shared layer.
    network = make_network(6, 3, 2, hidden=4)
    _, law_scores = network(torch.randn(5, 6))
    law_scores.sum().backward()
    assert network.shared[0].weight.grad is not None
    assert network.shared[0].weight.grad.abs().sum() > 0
    # And the danger head got no gradient from a law-only loss.
    assert network.danger_head.weight.grad is None


# ---------------------------------------------------------------------------
# Block 3: train_network. A tiny learnable problem: danger "yes" when the first number is positive,
# law "yes" when the second number is positive.
# ---------------------------------------------------------------------------
from boxes.network import train_network


def _learnable_data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    Y_danger = np.stack([X[:, 0] > 0, X[:, 0] <= 0], axis=1).astype(float)
    law = (X[:, 1] > 0).astype(float)[:, None]
    Y_law = np.concatenate([law, 1 - law], axis=1)
    return make_tensors(X, Y_danger, Y_law, list(range(n)))


def test_train_network_learns_and_returns_a_history():
    network, history = train_network(make_network(4, 2, 2, hidden=16), _learnable_data(),
                                     max_epochs=200, learning_rate=0.05)
    assert list(history.columns) == ["epoch", "train_loss", "val_loss"]
    assert history["epoch"].tolist() == list(range(1, len(history) + 1))
    assert history["train_loss"].iloc[-1] < history["train_loss"].iloc[0] / 5      # it really learned


def test_train_network_stops_early_when_validation_stops_improving():
    _, history = train_network(make_network(4, 2, 2, hidden=16), _learnable_data(),
                               max_epochs=500, patience=5, learning_rate=0.05)
    assert len(history) < 500
    best_epoch = int(history["val_loss"].idxmin()) + 1
    assert len(history) == best_epoch + 5                      # it waited exactly `patience` epochs


def test_train_network_returns_the_best_weights_in_eval_mode():
    data = _learnable_data()
    network, history = train_network(make_network(4, 2, 2, hidden=16), data, max_epochs=200, learning_rate=0.05)
    assert not network.training                                 # eval mode: dropout is off
    loss = torch.nn.BCEWithLogitsLoss()
    with torch.no_grad():
        danger, law = network(data["X_val"])
        val_loss = (loss(danger, data["Y_danger_val"]) + loss(law, data["Y_law_val"])).item()
    assert val_loss == pytest.approx(history["val_loss"].min(), abs=1e-5)   # the weights of the BEST epoch


def test_train_network_gives_the_same_history_with_the_same_seed():
    data = _learnable_data()
    _, first = train_network(make_network(4, 2, 2, hidden=16), data, max_epochs=30, seed=1)
    _, again = train_network(make_network(4, 2, 2, hidden=16), data, max_epochs=30, seed=1)
    assert np.allclose(first.values, again.values)


def test_train_network_with_class_weights_runs():
    network, history = train_network(make_network(4, 2, 2, hidden=16), _learnable_data(),
                                     balanced=True, max_epochs=40, learning_rate=0.05)
    assert len(history) >= 1 and history["val_loss"].notna().all()


# ---------------------------------------------------------------------------
# Block 4: network_guess. A fake network with fixed scores, so we can check the picking.
# ---------------------------------------------------------------------------
from torch import nn

from boxes.network import network_guess

DANGER_CLASSES = ["Chemical", "Choking", "Fire", "Injuries"]
LAW_CLASSES = ["Law A", "Law B"]


class FakeNetwork(nn.Module):
    """Looks like the real network: it has a weight, and gives back fixed danger and law scores."""

    def __init__(self, danger_scores, law_scores):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))
        self.danger_scores = torch.tensor(danger_scores)
        self.law_scores = torch.tensor(law_scores)

    def forward(self, x):
        return self.danger_scores, self.law_scores


def test_network_guess_takes_the_highest_score_for_each_head():
    network = FakeNetwork([[0.1, 0.2, 0.9, 2.0], [3.0, 0.0, 0.0, 1.0]], [[-1.0, 2.0], [5.0, -5.0]])
    danger, law = network_guess(network, np.zeros((2, 4)), DANGER_CLASSES, LAW_CLASSES)
    assert danger == [["Injuries"], ["Chemical"]]
    assert law == [["Law B"], ["Law A"]]


def test_network_guess_gives_one_guess_per_alert_in_the_same_order():
    network = FakeNetwork([[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0]], [[1.0, 0], [0, 1.0], [1.0, 0]])
    danger, law = network_guess(network, np.zeros((3, 4)), DANGER_CLASSES, LAW_CLASSES)
    assert danger == [["Chemical"], ["Choking"], ["Fire"]]
    assert law == [["Law A"], ["Law B"], ["Law A"]]
    assert all(len(g) == 1 for g in danger + law)


def test_network_guess_tie_goes_to_the_first_name():
    network = FakeNetwork([[0.0, 1.0, 1.0, 0.0]], [[0.5, 0.5]])
    danger, law = network_guess(network, np.zeros((1, 4)), DANGER_CLASSES, LAW_CLASSES)
    assert danger == [["Choking"]] and law == [["Law A"]]


def test_network_guess_switches_dropout_off_and_changes_no_weights():
    # Even if the network was left in training mode, the guess must not use dropout.
    network = make_network(4, 3, 2, hidden=50, dropout=0.5)
    network.train()
    before = [p.clone() for p in network.parameters()]
    X = np.random.default_rng(0).normal(size=(10, 4))
    first = network_guess(network, X, ["a", "b", "c"], ["x", "y"])
    second = network_guess(network, X, ["a", "b", "c"], ["x", "y"])
    assert not network.training
    assert first == second                                    # dropout off: the same guesses twice
    assert all(torch.equal(b, a) for b, a in zip(before, network.parameters()))


def test_network_guess_after_real_training_finds_the_tiny_pattern():
    # The tiny learnable problem: danger 0 when the first number is positive, law 0 when the second is.
    data = _learnable_data()
    network, _ = train_network(make_network(4, 2, 2, hidden=16), data, max_epochs=200, learning_rate=0.05)
    X = np.array([[2.0, 2.0, 0, 0], [-2.0, -2.0, 0, 0]])
    danger, law = network_guess(network, X, ["pos", "neg"], ["pos", "neg"])
    assert danger == [["pos"], ["neg"]] and law == [["pos"], ["neg"]]


# ---------------------------------------------------------------------------
# Options added for the improvement experiments. Every default must give the original behaviour.
# ---------------------------------------------------------------------------
from boxes.network import _focal_loss, _rarity_weights, class_weights


def test_extra_hidden_layers_and_layer_norm_change_the_shape_but_not_the_outputs_shape():
    plain = make_network(8, 3, 2, hidden=16)
    deep = make_network(8, 3, 2, hidden=16, n_hidden_layers=3, norm=True)
    assert len(plain.shared) == 3                       # Linear, ReLU, Dropout (the original)
    assert len(deep.shared) == 3 * 4 - 1 + 1            # first block 4 parts, two more blocks of 4
    danger, law = deep(torch.randn(5, 8))
    assert danger.shape == (5, 3) and law.shape == (5, 2)


def test_the_default_network_is_unchanged_by_the_new_options():
    # Same seed, default options -> the same starting weights as an explicit one-layer, no-norm network.
    a = make_network(8, 3, 2, seed=4).shared[0].weight
    b = make_network(8, 3, 2, seed=4, n_hidden_layers=1, norm=False).shared[0].weight
    assert torch.equal(a, b)


def test_class_weights_power_and_cap():
    Y = torch.tensor([[1.0, 0.0]] * 1 + [[0.0, 1.0]] * 99)       # type 0 has 1 example, type 1 has 99
    full = class_weights(Y, True)
    root = class_weights(Y, True, power=0.5)
    assert full[0].item() == pytest.approx(99.0) and root[0].item() == pytest.approx(99.0 ** 0.5)
    assert class_weights(Y, True, max_weight=10.0)[0].item() == 10.0
    assert class_weights(Y, False) is None


def test_focal_loss_is_smaller_than_plain_loss_for_easy_examples_and_zero_gamma_matches_plain():
    scores = torch.tensor([[4.0, -4.0], [0.2, -0.1]])
    targets = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    plain = torch.nn.functional.binary_cross_entropy_with_logits(scores, targets)
    assert _focal_loss(scores, targets, gamma=0.0).item() == pytest.approx(plain.item())
    assert _focal_loss(scores, targets, gamma=2.0).item() < plain.item()


def test_rarity_weights_draw_rows_with_rare_types_more_often():
    Yd = torch.tensor([[1.0, 0.0]] * 9 + [[0.0, 1.0]])           # type 1 is rare (1 row of 10)
    Yl = torch.ones(10, 1)
    weights = _rarity_weights(Yd, Yl, power=1.0)
    assert weights[9] > weights[0] * 5


def test_train_network_options_all_run_and_the_defaults_are_unchanged():
    data = _learnable_data()
    base_net, base_history = train_network(make_network(4, 2, 2, hidden=16), data, max_epochs=30, learning_rate=0.05)
    explicit_net, explicit_history = train_network(
        make_network(4, 2, 2, hidden=16), data, max_epochs=30, learning_rate=0.05, weight_decay=0.0, loss="bce",
        head_weights=(1.0, 1.0), weight_power=1.0, sampler_power=0.0, stop_on="loss")
    assert np.allclose(base_history.values, explicit_history.values)      # defaults = the original training
    options = [dict(weight_decay=0.01), dict(loss="focal"), dict(head_weights=(1.0, 0.5)),
               dict(balanced=True, weight_power=0.5), dict(sampler_power=0.5), dict(stop_on="macro_f1")]
    for extra in options:
        _, history = train_network(make_network(4, 2, 2, hidden=16, n_hidden_layers=2, norm=True), data,
                                   max_epochs=10, learning_rate=0.05, **extra)
        assert len(history) >= 1 and history["val_loss"].notna().all(), extra
    assert "val_macro_f1" in history.columns                               # the last option was stop_on="macro_f1"
