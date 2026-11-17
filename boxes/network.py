"""The neural network (S5): one PyTorch network that guesses the danger AND the law.

Block 1 of 5: make_tensors. It turns the tables into PyTorch tensors and splits the library
into a training part and a validation part.
Block 2 of 5: make_network. It builds the empty network: one shared layer and two heads.
Block 3 of 5: train_network. The training loop, with early stopping on the validation part.
Block 4 of 5: network_guess. The raw scores become one danger guess and one law guess per alert.
(Scoring is in boxes/baseline.py, with the other methods.)

Why a validation part: a network can memorise the library. We watch it on a held-out part
of the LIBRARY to decide when to stop training. Dev is never used for that; dev is only for
the final score.
"""
import copy

import numpy as np
import pandas as pd
import torch
# nn holds PyTorch's ready-made building blocks: layers (Linear), rules (ReLU), Dropout, ...
from torch import nn
# DataLoader hands out the training alerts in shuffled batches; TensorDataset bundles the tables.
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
# GroupShuffleSplit is a ready-made scikit-learn tool: it shuffles whole GROUPS and sends
# each group to one side only. We use it so twin alerts never end up on both sides.
from sklearn.model_selection import GroupShuffleSplit


def make_tensors(X: np.ndarray, Y_danger: np.ndarray, Y_law: np.ndarray, twin_groups: list,
                 validation_share: float = 0.2, seed: int = 0) -> dict[str, torch.Tensor]:
    """Split the library into training and validation, and turn everything into float32 tensors.

    X           = one row of 768 numbers per library alert
    Y_danger    = one row of 0s and 1s per library alert (the true dangers), same row order as X
    Y_law       = the same for the laws
    twin_groups = one twin-group number per row, in X's row order
    validation_share = about this share of the alerts goes to validation (it counts GROUPS,
                       so the real share can differ a little)
    seed        = a fixed shuffle, so the same data gives the same split every time
    Out: a dictionary of six tensors: X_train, Y_danger_train, Y_law_train, X_val,
         Y_danger_val, Y_law_val. A twin group is either all in training or all in validation.

    Real example: the library, X 11,913 x 768, Y_danger 11,913 x 18, Y_law 11,913 x 32
      -> 9,521 training rows and 2,392 validation rows (20.08%), no twin group on both sides.
    Tiny example: twin groups [1, 1, 2, 3, 4, 4], validation_share 0.34, seed 0
      -> 2 of the 4 groups go to validation; rows 0 and 1 are always on the same side;
         X_train and X_val together have 6 rows.
    """
    # Safety check: every table needs one row per alert, otherwise the same
    # row number would point at different alerts in different tables.
    if not (len(X) == len(Y_danger) == len(Y_law) == len(twin_groups)):
        raise ValueError("X, Y_danger, Y_law and twin_groups must have the same number of rows")

    # Step 1: ask the splitter for the row numbers of each side.
    # n_splits=1 means one split. test_size is the share that is held out (for us: validation).
    # split() hands back its result as a stream, and next() takes the first (only) one.
    splitter = GroupShuffleSplit(n_splits=1, test_size=validation_share, random_state=seed)
    train_rows, val_rows = next(splitter.split(X, groups=twin_groups))

    # A small helper for steps 2 to 4: pick the rows from a table and make a float32 tensor.
    # float32 is the number type PyTorch layers expect.
    def cut(table: np.ndarray, rows: np.ndarray) -> torch.Tensor:
        return torch.tensor(np.asarray(table)[rows], dtype=torch.float32)

    # Steps 2 to 4: cut X, Y_danger and Y_law with the SAME row numbers, so row 5 of X
    # stays the same alert as row 5 of both answer tables.
    # Step 5: hand back the six pieces.
    return {
        "X_train": cut(X, train_rows),
        "Y_danger_train": cut(Y_danger, train_rows),
        "Y_law_train": cut(Y_law, train_rows),
        "X_val": cut(X, val_rows),
        "Y_danger_val": cut(Y_danger, val_rows),
        "Y_law_val": cut(Y_law, val_rows),
    }

class TwoHeadNetwork(nn.Module):
    """The blueprint: one shared part, then two heads (one for the danger, one for the law).

    __init__ is the PARTS LIST (it runs once, when the network is made).
    forward is the DATA PATH (it runs every time we call network(X)).
    """

    def __init__(self, n_inputs: int, n_danger: int, n_law: int, hidden: int, dropout: float,
                 n_hidden_layers: int = 1, norm: bool = False):
        # PyTorch's own set-up. This must always be the first line, written the same way.
        super().__init__()

        # The shared part: three steps run in a row, whatever the head.
        #   Linear:  n_inputs numbers in, `hidden` numbers out (each out = weighted sum of the inputs)
        #   ReLU:    every negative number becomes 0, so the network can bend (not only a straight line)
        #   Dropout: while TRAINING, switches off a random share of the hidden numbers, so the
        #            network cannot lean on any single one. It does nothing when we call .eval().
        # Options: n_hidden_layers > 1 stacks more Linear+ReLU+Dropout blocks; norm=True adds a
        # LayerNorm (it keeps the hidden numbers on a steady scale, which makes training steadier).
        # With the defaults (1 layer, no norm) this is exactly the original network.
        layers = [nn.Linear(n_inputs, hidden)]
        if norm:
            layers.append(nn.LayerNorm(hidden))
        layers += [nn.ReLU(), nn.Dropout(dropout)]
        for _ in range(n_hidden_layers - 1):
            layers.append(nn.Linear(hidden, hidden))
            if norm:
                layers.append(nn.LayerNorm(hidden))
            layers += [nn.ReLU(), nn.Dropout(dropout)]
        self.shared = nn.Sequential(*layers)

        # The two heads: each turns the hidden numbers into raw scores (logits) for its answer.
        self.danger_head = nn.Linear(hidden, n_danger)
        self.law_head = nn.Linear(hidden, n_law)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # The alerts go through the shared part ...
        hidden_numbers = self.shared(x)
        # ... and the SAME hidden numbers go to both heads. This sharing is the multi-task idea.
        return self.danger_head(hidden_numbers), self.law_head(hidden_numbers)


def make_network(n_inputs: int, n_danger: int, n_law: int, hidden: int = 256,
                 dropout: float = 0.2, seed: int = 0, n_hidden_layers: int = 1, norm: bool = False) -> TwoHeadNetwork:
    """Build the empty network (nothing is learned yet). Block 2.

    n_inputs = numbers per alert (768)         n_danger = number of dangers (18)
    n_law    = number of laws (32)             hidden   = size of the shared middle layer
    dropout  = share of hidden numbers switched off while training
    seed     = a fixed starting point, so the starting weights are the same every run
    Out: the network. network(X) gives back two tensors of RAW scores (logits):
         danger scores (n x n_danger) and law scores (n x n_law). They are not chances yet.

    Real example: make_network(768, 18, 32, hidden=256, dropout=0.2)
      network(X_train[:3]) -> a 3 x 18 and a 3 x 32 table; about 209,700 weights in all.
    Tiny example: make_network(4, 3, 2, hidden=5) on 2 alerts of 4 numbers -> 2 x 3 and 2 x 2.
    """
    # Step 1: fix the seed. The weights start as small random numbers; with the same seed
    # they start the same way every time.
    torch.manual_seed(seed)

    # Steps 2 to 5: build one network from the blueprint and give it back (untrained).
    return TwoHeadNetwork(n_inputs, n_danger, n_law, hidden, dropout, n_hidden_layers, norm)


def class_weights(Y: torch.Tensor, balanced: bool, max_weight: float | None = None, power: float = 1.0):
    """The weight of a mistake for each type: (alerts without it) / (alerts with it), counted on Y.

    A rare type gets a big weight. balanced=False gives None (every mistake costs the same).
    max_weight caps the weights (None = no cap): a type with 1 example would otherwise get a
    weight of thousands, which makes training jumpy.
    """
    if not balanced:
        return None
    positives = Y.sum(dim=0)
    negatives = len(Y) - positives
    weights = (negatives / positives.clamp(min=1)) ** power
    if max_weight is not None:
        weights = weights.clamp(max=max_weight)
    return weights


def _focal_loss(scores: torch.Tensor, targets: torch.Tensor, gamma: float) -> torch.Tensor:
    """Focal loss: the usual yes/no loss, but easy examples count less (by (1 - p_t) ** gamma).

    p_t is the chance the network gave to the RIGHT answer. If it is already sure (p_t near 1),
    the example barely counts, so the training effort goes to the hard examples.
    """
    plain = nn.functional.binary_cross_entropy_with_logits(scores, targets, reduction="none")
    right_chance = torch.exp(-plain)
    return ((1 - right_chance) ** gamma * plain).mean()


def _rarity_weights(Y_danger: torch.Tensor, Y_law: torch.Tensor, power: float) -> torch.Tensor:
    """How often each training row should be drawn: rows with a RARE type are drawn more often.

    For each type, (rows / rows with that type) ** power. A row takes the biggest weight of its
    types, in either head. A row with no type at all keeps weight 1.
    """
    def per_row(Y):
        type_weight = (len(Y) / Y.sum(dim=0).clamp(min=1)) ** power
        row_weight = (Y * type_weight).max(dim=1).values
        return torch.where(row_weight > 0, row_weight, torch.ones_like(row_weight))
    return torch.maximum(per_row(Y_danger), per_row(Y_law))


def _top1_scores(scores: torch.Tensor, Y: torch.Tensor) -> tuple[float, float]:
    """Hit rate and macro-F1 of the top-1 guess, straight from raw scores and a 0/1 answer table.

    The same definitions as the scorecard: a hit = the top guess is one of the true values;
    macro-F1 averages only the types that are true somewhere in these rows.
    """
    predicted = scores.argmax(dim=1)
    hit = Y[torch.arange(len(Y)), predicted].mean().item()
    P = torch.nn.functional.one_hot(predicted, Y.shape[1]).float()
    hits, wrong, misses = (P * Y).sum(0), (P * (1 - Y)).sum(0), (Y * (1 - P)).sum(0)
    denominator = 2 * hits + wrong + misses
    f1 = torch.where(denominator > 0, 2 * hits / denominator.clamp(min=1e-12), torch.zeros_like(hits))
    return hit, f1[Y.sum(0) > 0].mean().item()


def validation_report(network: TwoHeadNetwork, X: torch.Tensor, Y_danger: torch.Tensor, Y_law: torch.Tensor) -> dict:
    """Top-1 hit rate and macro-F1 of both heads on a part of the LIBRARY (for example the validation part).

    Use this to choose settings. It never touches dev.
    """
    network.eval()
    device = next(network.parameters()).device
    with torch.no_grad():
        danger_scores, law_scores = network(X.to(device))
    danger_hit, danger_f1 = _top1_scores(danger_scores.cpu(), Y_danger)
    law_hit, law_f1 = _top1_scores(law_scores.cpu(), Y_law)
    return {"danger_hit_rate": danger_hit, "danger_macro_f1": danger_f1, "law_hit_rate": law_hit, "law_macro_f1": law_f1}


def train_network(network: TwoHeadNetwork, data: dict[str, torch.Tensor], balanced: bool = False,
                  max_epochs: int = 100, patience: int = 5, learning_rate: float = 1e-3,
                  batch_size: int = 128, seed: int = 0, max_weight: float | None = None,
                  weight_decay: float = 0.0, loss: str = "bce", focal_gamma: float = 2.0,
                  head_weights: tuple[float, float] = (1.0, 1.0), weight_power: float = 1.0,
                  sampler_power: float = 0.0, stop_on: str = "loss") -> tuple[TwoHeadNetwork, pd.DataFrame]:
    """Train the network on the training part, and stop early using the validation part. Block 3.

    network  = the empty network from make_network
    data     = the six tensors from make_tensors (training and validation of the LIBRARY; never dev)
    balanced = True: a mistake on a rare type costs more (class weights, like in S4)
    max_epochs, patience, learning_rate, batch_size, seed = the settings (we do not tune them on dev)
    max_weight = a cap for the class weights (None = no cap)
    Options for experiments (the defaults give the original training exactly):
      weight_decay  > 0: AdamW with a gentle push to keep weights small (against memorising)
      loss          "bce" (default) or "focal" (easy examples count less; class weights are not used)
      head_weights  how much the danger loss and the law loss count in the total, e.g. (1.0, 0.5)
      weight_power  class weights ** this (0.5 = square root, gentler)
      sampler_power > 0: rows with a rare type are drawn more often in each epoch
      stop_on       "loss" (default) or "macro_f1": early stopping watches the validation macro-F1
    Out: (network, history)
      network = the network with the weights of the BEST epoch (the lowest validation loss),
                in eval mode and on the CPU, ready for guessing
      history = one row per epoch: epoch, train_loss, val_loss (danger loss + law loss)

    Tiny example: 200 made-up alerts where the danger is "yes" when the first number is positive
      -> the training loss falls epoch by epoch, and training stops `patience` epochs after the best one.
    Real library: 9,521 training and 2,392 validation rows, about 75 nudges per epoch.
    """
    # Step 1: set up.
    # A fixed seed: the same data and settings give the same network every time.
    torch.manual_seed(seed)
    # Use the GPU if there is one. The data is small, so the CPU would also be fast.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    network = network.to(device)

    # The validation tables go to the device once. They are used in whole, never in batches.
    X_val, Yd_val, Yl_val = (data[name].to(device) for name in ("X_val", "Y_danger_val", "Y_law_val"))

    # Class weights for each head, counted on the TRAINING part (see class_weights above).
    # max_weight caps them. None means every mistake costs the same (or no cap).
    def weights_for(Y: torch.Tensor):
        weights = class_weights(Y, balanced, max_weight, weight_power)
        return None if weights is None else weights.to(device)

    # One loss for each head. BCEWithLogitsLoss works on raw scores: each type is its own yes/no.
    def make_loss(pos_weight):
        if loss == "focal":
            return lambda scores, targets: _focal_loss(scores, targets, focal_gamma)
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    loss_danger = make_loss(weights_for(data["Y_danger_train"]))
    loss_law = make_loss(weights_for(data["Y_law_train"]))
    w_danger, w_law = head_weights

    # The optimizer: Adam nudges every weight of the network. learning_rate = the size of a nudge.
    # With weight_decay > 0 we use AdamW, which also pulls the weights gently toward 0.
    if weight_decay > 0:
        optimizer = torch.optim.AdamW(network.parameters(), lr=learning_rate, weight_decay=weight_decay)
    else:
        optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)

    # The batch loader: bundles X and both answer tables, and hands them out in shuffled batches
    # of batch_size alerts, in a new order every epoch. Its own seeded generator keeps it repeatable.
    n_train = len(data["X_train"])
    dataset = TensorDataset(data["X_train"], data["Y_danger_train"], data["Y_law_train"])
    generator = torch.Generator().manual_seed(seed)
    if sampler_power > 0:
        # Oversampling: draw rows with a probability that grows with the rarity of their types.
        sampler = WeightedRandomSampler(_rarity_weights(data["Y_danger_train"], data["Y_law_train"], sampler_power),
                                        num_samples=n_train, replacement=True, generator=generator)
        loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler)
    else:
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator)

    # Things we keep track of during training.
    rows = []                      # the history, one dictionary per epoch
    best_val_loss = float("inf")   # the lowest validation loss so far
    best_score = float("-inf")    # the highest validation macro-F1 so far (stop_on="macro_f1")
    best_weights = None            # a copy of the weights at that moment
    epochs_waited = 0              # epochs in a row without a new best

    for epoch in range(1, max_epochs + 1):
        # Step 2: train for one epoch. train() switches dropout ON.
        network.train()
        loss_sum = 0.0
        for x, y_danger, y_law in loader:
            x, y_danger, y_law = x.to(device), y_danger.to(device), y_law.to(device)
            # Guess: the raw scores of this batch.
            danger_scores, law_scores = network(x)
            # Measure: how wrong, danger plus law.
            loss = w_danger * loss_danger(danger_scores, y_danger) + w_law * loss_law(law_scores, y_law)
            # Clear the gradients of the last batch (they would add up otherwise).
            optimizer.zero_grad()
            # Backward: work out which way every weight should move.
            loss.backward()
            # Step: nudge every weight a little.
            optimizer.step()
            # Add up the loss, weighted by the batch size, for the epoch's average.
            loss_sum += loss.item() * len(x)

        # Step 3: check on validation. eval() switches dropout OFF; no_grad means "just look,
        # do not prepare for learning". Nothing changes in the network here.
        network.eval()
        with torch.no_grad():
            val_danger, val_law = network(X_val)
            val_loss = (w_danger * loss_danger(val_danger, Yd_val) + w_law * loss_law(val_law, Yl_val)).item()
        rows.append({"epoch": epoch, "train_loss": loss_sum / n_train, "val_loss": val_loss})

        # Which epoch counts as "better"? By default the lower validation loss. With stop_on="macro_f1"
        # it is the higher mean of the danger and law macro-F1 (the number we are judged on).
        if stop_on == "macro_f1":
            score = (_top1_scores(val_danger.cpu(), data["Y_danger_val"])[1]
                     + _top1_scores(val_law.cpu(), data["Y_law_val"])[1]) / 2
            rows[-1]["val_macro_f1"] = score
            improved = score > best_score
            best_score = max(best_score, score)
        else:
            improved = val_loss < best_val_loss

        # Step 4: early stopping. A new best: keep a COPY of the weights (deepcopy, so the copy
        # does not change as training goes on) and start counting again.
        if improved:
            best_val_loss = min(best_val_loss, val_loss)
            best_weights = copy.deepcopy(network.state_dict())
            epochs_waited = 0
        else:
            # No new best. Stop once we have waited `patience` epochs in a row.
            epochs_waited += 1
            if epochs_waited >= patience:
                break

    # Step 5: put the weights of the best epoch back, switch to eval mode (dropout off),
    # move the network back to the CPU for guessing, and give back the network and the history.
    network.load_state_dict(best_weights)
    network.eval()
    return network.cpu(), pd.DataFrame(rows)


def network_guess(network: TwoHeadNetwork, X_new: np.ndarray, danger_classes: list[str],
                  law_classes: list[str]) -> tuple[list[list[str]], list[list[str]]]:
    """One danger guess and one law guess per alert: the type with the highest chance. Block 4.

    network        = the trained network from train_network
    X_new          = one row of 768 numbers per alert (here the dev alerts, made without risk text)
    danger_classes = the 18 danger names from make_answers (column 0 of the danger scores is danger_classes[0])
    law_classes    = the 32 law names from make_answers
    Out: (danger_guesses, law_guesses). Each is one list of guesses per alert, in the same order as
         X_new, like [["Injuries"], ["Chemical"]]. This is the same shape as every other method,
         so scorecard can mark it.

    Real-style example: danger chances 0.07, 0.12, 0.31, 0.61 for ["Chemical", "Choking", "Fire", "Injuries"]
      -> ["Injuries"]. If two types tie for the highest chance, the first name in the list wins.
    """
    # Step 1: put the network in eval mode (dropout OFF). A guess must never use dropout.
    network.eval()

    # Step 2: turn the numpy table into a float32 tensor, on the same device as the network.
    device = next(network.parameters()).device
    x = torch.tensor(np.asarray(X_new), dtype=torch.float32, device=device)

    # Step 3: get the raw scores. no_grad means "just look, do not prepare for learning":
    # it is faster, and nothing in the network changes.
    with torch.no_grad():
        danger_scores, law_scores = network(x)

    # Step 4: raw scores -> chances between 0 and 1, with the sigmoid. The highest score
    # always has the highest chance, so the pick is the same; the chances are for looking at.
    danger_chances = torch.sigmoid(danger_scores)
    law_chances = torch.sigmoid(law_scores)

    # Step 5: for each alert (each row), the column of the highest chance, as a name in a list of one.
    # argmax gives the FIRST highest column when there is a tie (A to Z, as the classes are sorted).
    danger_guesses = [[danger_classes[column]] for column in danger_chances.argmax(dim=1).tolist()]
    law_guesses = [[law_classes[column]] for column in law_chances.argmax(dim=1).tolist()]

    # Step 6: the two lists of guesses.
    return danger_guesses, law_guesses
