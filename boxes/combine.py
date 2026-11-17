"""Ideas that change the GUESS, not the training (on top of trained networks).

1. Ensemble:         average the raw scores of several networks (different seeds).
2. Logit adjustment: raw score minus tau * log(how common the type is). A common type (Chemical)
                     gets a push down, a rare type a push up. tau = 0 changes nothing.
3. Vote blend:       mix the network's chances with the vote of the 5 nearest library alerts:
                     (1 - alpha) * network chance + alpha * (share of the 5 neighbours that have the type).

tau and alpha are chosen on the LIBRARY's validation part only. The vote for the validation rows
looks only at the TRAINING rows (a validation alert must not find itself or its twins).
For dev, the vote looks at the whole library, as the vote baseline always did.
"""
import numpy as np
import torch

from boxes.network import TwoHeadNetwork, _top1_scores
from boxes.probes import top_k_neighbours


def raw_scores(network: TwoHeadNetwork, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The raw danger and law scores of a trained network (eval mode, no learning), on the CPU."""
    network.eval()
    device = next(network.parameters()).device
    with torch.no_grad():
        danger, law = network(torch.as_tensor(X, dtype=torch.float32).to(device))
    return danger.cpu(), law.cpu()


def ensemble_scores(networks: list[TwoHeadNetwork], X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The mean of the raw scores of several networks, for each head."""
    pairs = [raw_scores(network, X) for network in networks]
    return torch.stack([p[0] for p in pairs]).mean(dim=0), torch.stack([p[1] for p in pairs]).mean(dim=0)


def type_prior(Y: torch.Tensor) -> torch.Tensor:
    """How common each type is among the training rows: rows with the type / all rows (never exactly 0)."""
    return (Y.sum(dim=0).clamp(min=1) / len(Y)).float()


def adjust_scores(scores: torch.Tensor, prior: torch.Tensor, tau: float) -> torch.Tensor:
    """Logit adjustment: score - tau * log(prior). tau = 0 gives the scores back unchanged."""
    return scores - tau * torch.log(prior)


def vote_shares(X_query: np.ndarray, X_library: np.ndarray, Y_library: torch.Tensor, k: int = 5) -> torch.Tensor:
    """For each query: the share (0 to 1) of its k nearest library rows that have each type.

    All numbers have length 1, so the nearest rows are the ones with the biggest plain multiplication.
    Out: one row per query, one column per type of Y_library.
    """
    row_numbers = list(range(len(X_library)))
    neighbours, _ = top_k_neighbours(np.asarray(X_query, dtype=np.float32), np.asarray(X_library, dtype=np.float32),
                                     row_numbers, k=k)
    Y = Y_library.float()
    return torch.stack([Y[torch.as_tensor(row)].mean(dim=0) for row in neighbours])


def blend(scores: torch.Tensor, shares: torch.Tensor, alpha: float) -> torch.Tensor:
    """(1 - alpha) * network chance + alpha * vote share. alpha = 0 is the network alone."""
    return (1 - alpha) * torch.sigmoid(scores) + alpha * shares


def head_score(final: torch.Tensor, Y: torch.Tensor) -> tuple[float, float]:
    """Top-1 hit rate and macro-F1 of any score table against the true 0/1 table."""
    return _top1_scores(final, Y)


def choose_for_head(scores: torch.Tensor, shares: torch.Tensor, prior: torch.Tensor, Y_val: torch.Tensor,
                    taus=(0.0, 0.25, 0.5, 0.75, 1.0), alphas=(0.0, 0.25, 0.5, 0.75)):
    """Try every (tau, alpha) for ONE head on the validation part. The best is the one with the biggest
    mean of (hit rate + macro-F1) / 2. Out: (best tau, best alpha, table of all tries as a list of dicts).
    """
    tries = []
    for tau in taus:
        adjusted = adjust_scores(scores, prior, tau)
        for alpha in alphas:
            final = blend(adjusted, shares, alpha)
            hit, f1 = head_score(final, Y_val)
            tries.append({"tau": tau, "alpha": alpha, "hit_rate": hit, "macro_f1": f1, "criterion": (hit + f1) / 2})
    best = max(tries, key=lambda t: t["criterion"])
    return best["tau"], best["alpha"], tries
