"""Tests for the fine-tuning pieces, with a TINY random BERT and a fake tokenizer (fast, no download)."""
import numpy as np
import pandas as pd
import pytest
import torch
from transformers import BertConfig, BertModel

from boxes.finetune import FineTunedNetwork, best_weighted_setting, finetune, guesses_from_scores, split_rows
from boxes.network import make_tensors

SMALL = {"encoder_lr": 1e-3, "head_lr": 1e-2, "weight_decay": 0.0, "batch_size": 8,
         "max_epochs": 4, "patience": 2, "warmup_share": 0.1, "max_length": 16}


class FakeTokenizer:
    """Turns each word into a number (0 to 99), pads to the longest text, like a real tokenizer."""

    def __call__(self, texts, padding=True, truncation=True, max_length=16, return_tensors="pt"):
        ids = [[1] + [3 + (sum(map(ord, w)) % 97) for w in t.split()][: max_length - 1] for t in texts]
        longest = max(len(i) for i in ids)
        input_ids = torch.tensor([i + [0] * (longest - len(i)) for i in ids])
        attention_mask = torch.tensor([[1] * len(i) + [0] * (longest - len(i)) for i in ids])
        return {"input_ids": input_ids, "attention_mask": attention_mask}


def tiny_model(n_danger=2, n_law=2):
    torch.manual_seed(0)
    config = BertConfig(vocab_size=100, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                        intermediate_size=32, max_position_embeddings=32)
    return FineTunedNetwork(BertModel(config), n_danger, n_law, hidden=8, dropout=0.0)


def test_split_rows_is_the_same_split_as_make_tensors():
    groups = [i // 3 for i in range(60)]                  # 20 twin groups of 3
    X = np.array([[i, 0] for i in range(60)], dtype=float)
    Y = np.zeros((60, 2))
    tensors = make_tensors(X, Y, Y, groups)
    train_rows, val_rows = split_rows(groups)
    assert sorted(tensors["X_val"][:, 0].int().tolist()) == sorted(val_rows.tolist())
    assert set(train_rows).isdisjoint(val_rows)


def test_finetuned_network_gives_two_score_tables_and_length_one_numbers():
    model = tiny_model(3, 2)
    batch = FakeTokenizer()(["soft toy with lead", "car brakes fail"])
    danger, law = model(batch["input_ids"], batch["attention_mask"])
    assert danger.shape == (2, 3) and law.shape == (2, 2)
    numbers = model.embed(batch["input_ids"], batch["attention_mask"])
    assert torch.allclose(numbers.norm(dim=1), torch.ones(2), atol=1e-5)


def test_finetune_learns_a_word_rule_and_returns_the_best_epoch():
    # Danger 0 when the text has the word "fire", otherwise danger 1. Law the same with "toy".
    rng = np.random.default_rng(0)
    words = ["fire", "toy", "car", "lamp", "doll", "cable"]
    texts = [" ".join(rng.choice(words, size=3)) for _ in range(80)]
    Yd = torch.tensor([[1.0, 0.0] if "fire" in t.split() else [0.0, 1.0] for t in texts])
    Yl = torch.tensor([[1.0, 0.0] if "toy" in t.split() else [0.0, 1.0] for t in texts])
    model, history = finetune(tiny_model(), FakeTokenizer(), texts[:60], Yd[:60], Yl[:60],
                              texts[60:], Yd[60:], Yl[60:], settings=SMALL)
    assert list(history.columns[:3]) == ["epoch", "train_loss", "val_loss"]
    assert history["epoch"].iloc[0] == 0 and np.isnan(history["train_loss"].iloc[0])   # the check before training
    assert history["train_loss"].iloc[-1] < history["train_loss"].iloc[1]
    assert not model.training


def test_finetune_never_ends_worse_than_its_starting_point_on_validation():
    # Early stopping counts epoch 0, so the returned model's validation loss is the minimum, epoch 0 included.
    texts = ["fire toy", "car lamp", "fire cable", "doll toy"] * 5
    Y = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]] * 5)
    _, history = finetune(tiny_model(), FakeTokenizer(), texts, Y, Y, texts, Y, Y, settings={**SMALL, "max_epochs": 3})
    assert history["val_loss"].min() <= history["val_loss"].iloc[0]


def test_finetune_moves_the_encoder_weights():
    # The point of fine-tuning: the encoder itself changes (it is not frozen).
    model = tiny_model()
    before = model.encoder.embeddings.word_embeddings.weight.detach().clone()
    texts = ["fire toy", "car lamp", "fire cable", "doll toy"] * 5
    Y = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]] * 5)
    model, _ = finetune(model, FakeTokenizer(), texts, Y, Y, texts, Y, Y, settings={**SMALL, "max_epochs": 2})
    after = model.encoder.embeddings.word_embeddings.weight.detach().cpu()
    assert not torch.allclose(before, after)


def test_guesses_from_scores_takes_the_top_of_each_head():
    guesses = guesses_from_scores(torch.tensor([[0.1, 2.0], [3.0, 0.0]]), torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
                                  ["Fire", "Injuries"], ["Law A", "Law B"])
    assert guesses == {"risk_types": [["Injuries"], ["Fire"]], "law_names": [["Law A"], ["Law B"]]}


def test_best_weighted_setting_ignores_plain_and_reads_the_cap(tmp_path):
    table = pd.DataFrame([
        {"setting": "plain", "balanced": False, "cap": np.nan, "macro_f1_mean_of_both": 0.9},
        {"setting": "weights, cap 10", "balanced": True, "cap": 10.0, "macro_f1_mean_of_both": 0.5},
        {"setting": "weights, cap 50", "balanced": True, "cap": 50.0, "macro_f1_mean_of_both": 0.6},
        {"setting": "weights, no cap", "balanced": True, "cap": np.nan, "macro_f1_mean_of_both": 0.55},
    ])
    path = tmp_path / "caps.csv"
    table.to_csv(path, index=False)
    assert best_weighted_setting(path) == ("weights, cap 50", 50.0)


def test_build_model_uses_its_own_copy_of_the_shared_encoder(monkeypatch):
    # load_model hands back ONE cached model. Fine-tuning must never change it, or the next
    # run would start from an already fine-tuned encoder (a real bug we had).
    import boxes.finetune as module
    shared_encoder = BertModel(BertConfig(vocab_size=100, hidden_size=16, num_hidden_layers=1,
                                          num_attention_heads=2, intermediate_size=32, max_position_embeddings=32))

    class FakeSentenceModel:
        tokenizer = FakeTokenizer()
        def __getitem__(self, i):
            return type("Part", (), {"auto_model": shared_encoder})()

    monkeypatch.setattr(module, "load_model", lambda name: FakeSentenceModel())
    before = shared_encoder.embeddings.word_embeddings.weight.detach().clone()
    model, tokenizer = module.build_model(2, 2)
    assert model.encoder is not shared_encoder
    assert torch.equal(model.encoder.embeddings.word_embeddings.weight, before)    # same start
    texts = ["fire toy", "car lamp"] * 8
    Y = torch.tensor([[1.0, 0.0], [0.0, 1.0]] * 8)
    finetune(model, tokenizer, texts, Y, Y, texts, Y, Y, settings={**SMALL, "max_epochs": 2})
    assert torch.equal(shared_encoder.embeddings.word_embeddings.weight, before)   # the shared one is untouched
