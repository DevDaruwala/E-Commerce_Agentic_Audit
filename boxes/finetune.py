"""Fine-tune the encoder (bge) together with the two heads (S5 follow-up).

Until now bge was FROZEN: it only produced the 768 numbers, and the heads learned on top.
Here bge's own weights (about 110 million) learn too, so the numbers can change to separate
dangers and laws better. The input text is the same as always: category + product + description,
never the risk text.

Rules (the same as everywhere):
  - Training uses the library's TRAINING part only. Early stopping uses the library's VALIDATION
    part (whole twin groups, the same split as S5). Dev is only used to score finished models.
  - The settings are fixed in advance (standard fine-tuning values). Nothing is tuned on dev.
  - The original library, its embeddings and ChromaDB are only read; their fingerprints are
    checked before and after. New files go to data/experiments/finetune/.
  - The test split is never read.

Run it with:  python -m boxes.finetune
"""
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupShuffleSplit
from torch import nn

from boxes.baseline import VOTE, collect_guesses, compare_methods, vote_guesses
from boxes.classifier import make_answers
from boxes.network import TwoHeadNetwork, _top1_scores, class_weights, make_network, make_tensors, train_network
from boxes.preprocessing import DATA_DIR
from boxes.probes import BGE, V_PLAIN, library_vectors, load_dev, load_library, top_k_neighbours
from boxes.scorecard import scorecard
from boxes.similar_alerts import TEXT_VERSIONS, load_model
from boxes.undersample import fingerprint, originals_to_protect

EXPERIMENT_DIR = DATA_DIR / "experiments" / "finetune"
REPORTS = Path(__file__).resolve().parent.parent / "reports"

# The fixed fine-tuning settings (standard values for a BERT-size encoder; not tuned on dev).
SETTINGS = {"encoder_lr": 2e-5, "head_lr": 1e-3, "weight_decay": 0.01, "batch_size": 32,
            "max_epochs": 6, "patience": 2, "warmup_share": 0.1, "max_length": 128}

# Two recipes, both with fixed settings:
#   "random heads": the heads start from random weights (the plain recipe above)
#   "lp-ft":        "linear probing, then fine-tuning". First train the heads on the FROZEN numbers
#                   (the S5 network), then fine-tune everything starting from those heads, with a
#                   smaller step for the heads. A random head would push the encoder in noisy directions.
RECIPES = {"random heads": SETTINGS, "lp-ft": {**SETTINGS, "head_lr": 1e-4}}


def split_rows(twin_groups: list, validation_share: float = 0.2, seed: int = 0):
    """The training and validation row numbers: the SAME split as make_tensors (whole twin groups)."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=validation_share, random_state=seed)
    train_rows, val_rows = next(splitter.split(np.zeros(len(twin_groups)), groups=twin_groups))
    return train_rows, val_rows


class FineTunedNetwork(nn.Module):
    """bge (the encoder) + our two heads, trained together.

    The encoder turns tokens into numbers; we take the first token (CLS) and scale it to length 1,
    exactly as bge makes its embeddings. Those 768 numbers go into the same two-head network as S5.
    """

    def __init__(self, encoder: nn.Module, n_danger: int, n_law: int, hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        self.encoder = encoder
        self.heads = TwoHeadNetwork(encoder.config.hidden_size, n_danger, n_law, hidden, dropout)

    def embed(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        # The CLS token of the last layer, scaled to length 1 (bge's own recipe).
        cls = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        return F.normalize(cls.float(), dim=1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        return self.heads(self.embed(input_ids, attention_mask))


def build_model(n_danger: int, n_law: int, seed: int = 0, heads_from: TwoHeadNetwork | None = None):
    """A fresh bge encoder (from the local cache) with heads. Out: (model, tokenizer).

    heads_from: a trained S5 network whose weights become the starting heads (the LP-FT recipe).
    None: the heads start from random weights.
    """
    torch.manual_seed(seed)
    sentence_model = load_model(BGE)
    # The BERT part of the sentence-transformers model. load_model hands back ONE shared, cached model,
    # so we take a COPY: fine-tuning must never change the shared model (or the next run would start
    # from an already fine-tuned encoder).
    encoder = copy.deepcopy(sentence_model[0].auto_model)
    tokenizer = sentence_model.tokenizer
    model = FineTunedNetwork(encoder, n_danger, n_law)
    if heads_from is not None:
        model.heads.load_state_dict(heads_from.state_dict())
    return model, tokenizer


def train_probe(library: list[dict], balanced: bool = False, max_weight: float | None = None, seed: int = 0) -> TwoHeadNetwork:
    """Step 1 of LP-FT: the S5 network trained on the FROZEN numbers, with the same split.

    The library's frozen numbers are in the library file's order (checked earlier), so the
    split of make_tensors is the same as split_rows.
    """
    X, cards, _ = library_vectors(V_PLAIN, BGE)
    assert cards == [a["index"] for a in library], "the frozen numbers are not in library order"
    Y_danger, danger_classes = make_answers(library, "risk_types", cards)
    Y_law, law_classes = make_answers(library, "law_names", cards)
    data = make_tensors(X, Y_danger, Y_law, [a["twin_group"] for a in library])
    network = make_network(X.shape[1], len(danger_classes), len(law_classes), seed=seed)
    network, _ = train_network(network, data, balanced=balanced, seed=seed, max_weight=max_weight)
    return network


def _batches(n: int, batch_size: int, generator=None):
    """Row numbers in batches; shuffled when a generator is given, in order otherwise."""
    order = torch.randperm(n, generator=generator) if generator is not None else torch.arange(n)
    for start in range(0, n, batch_size):
        yield order[start:start + batch_size]


def _tokens(tokenizer, texts: list[str], device, max_length: int):
    """Tokenise a batch of texts, padded to the longest text in the batch."""
    batch = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    return batch["input_ids"].to(device), batch["attention_mask"].to(device)


def _all_scores(model, tokenizer, texts, device, max_length, batch_size=128):
    """Raw danger and law scores of many texts (eval mode, no learning), on the CPU."""
    model.eval()
    danger_parts, law_parts = [], []
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for rows in _batches(len(texts), batch_size):
            ids, mask = _tokens(tokenizer, [texts[i] for i in rows], device, max_length)
            danger, law = model(ids, mask)
            danger_parts.append(danger.float().cpu())
            law_parts.append(law.float().cpu())
    return torch.cat(danger_parts), torch.cat(law_parts)


def embed_with(model, tokenizer, texts, device, max_length=128, batch_size=128) -> np.ndarray:
    """The 768 numbers of many texts from the (fine-tuned) encoder, length 1, as a numpy table."""
    model.eval()
    parts = []
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for rows in _batches(len(texts), batch_size):
            ids, mask = _tokens(tokenizer, [texts[i] for i in rows], device, max_length)
            parts.append(model.embed(ids, mask).float().cpu())
    return F.normalize(torch.cat(parts), dim=1).numpy()


def finetune(model, tokenizer, texts_train, Yd_train, Yl_train, texts_val, Yd_val, Yl_val,
             balanced=False, max_weight=None, seed=0, settings=SETTINGS):
    """Train encoder + heads together on the training part; early stopping on the validation part.

    Out: (model with the weights of the best epoch, in eval mode; history table, one row per epoch).
    """
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # One loss for each head, with class weights if asked (counted on the training part).
    def weights_for(Y):
        w = class_weights(Y, balanced, max_weight)
        return None if w is None else w.to(device)
    loss_danger = nn.BCEWithLogitsLoss(pos_weight=weights_for(Yd_train))
    loss_law = nn.BCEWithLogitsLoss(pos_weight=weights_for(Yl_train))

    # AdamW with two speeds: small nudges for the pre-trained encoder, bigger for the new heads.
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": settings["encoder_lr"]},
        {"params": model.heads.parameters(), "lr": settings["head_lr"]},
    ], weight_decay=settings["weight_decay"])

    # Learning-rate schedule: warm up over the first 10% of steps, then go down to 0 in a straight line.
    steps_per_epoch = (len(texts_train) + settings["batch_size"] - 1) // settings["batch_size"]
    total_steps = steps_per_epoch * settings["max_epochs"]
    warmup = max(1, int(settings["warmup_share"] * total_steps))
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min((step + 1) / warmup, max(0.0, (total_steps - step) / max(1, total_steps - warmup))))

    generator = torch.Generator().manual_seed(seed)
    use_bf16 = device.type == "cuda"
    rows_out, best_loss, best_state, waited = [], float("inf"), None, 0

    def validate(epoch, train_loss, seconds):
        """Loss, hit rate and macro-F1 on the validation part; adds one row to the history."""
        val_danger, val_law = _all_scores(model, tokenizer, texts_val, device, settings["max_length"])
        with torch.no_grad():
            val_loss = (nn.BCEWithLogitsLoss(pos_weight=None if loss_danger.pos_weight is None else loss_danger.pos_weight.cpu())(val_danger, Yd_val)
                        + nn.BCEWithLogitsLoss(pos_weight=None if loss_law.pos_weight is None else loss_law.pos_weight.cpu())(val_law, Yl_val)).item()
        d_hit, d_f1 = _top1_scores(val_danger, Yd_val)
        l_hit, l_f1 = _top1_scores(val_law, Yl_val)
        rows_out.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                         "val_danger_hit_rate": d_hit, "val_danger_macro_f1": d_f1,
                         "val_law_hit_rate": l_hit, "val_law_macro_f1": l_f1, "seconds": seconds})
        print(f"  epoch {epoch}: train {train_loss:.4f} | val {val_loss:.4f} | "
              f"val danger F1 {d_f1:.4f} | val law F1 {l_f1:.4f} | {seconds:.0f}s", flush=True)
        return val_loss

    # Epoch 0: the starting point, before any learning. Early stopping counts it, so the result
    # can never be worse on validation than where we started (for LP-FT: the frozen network).
    best_loss = validate(0, float("nan"), 0.0)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for epoch in range(1, settings["max_epochs"] + 1):
        # Train for one epoch: guess, measure, clear, backward, step (as in S5), plus the schedule.
        model.train()
        loss_sum, started = 0.0, time.time()
        for rows in _batches(len(texts_train), settings["batch_size"], generator):
            ids, mask = _tokens(tokenizer, [texts_train[i] for i in rows], device, settings["max_length"])
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                danger_scores, law_scores = model(ids, mask)
            loss = loss_danger(danger_scores.float(), Yd_train[rows].to(device)) + loss_law(law_scores.float(), Yl_train[rows].to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            loss_sum += loss.item() * len(rows)

        # Check on the validation part (library only).
        val_loss = validate(epoch, loss_sum / len(texts_train), time.time() - started)

        # Early stopping on the validation loss; keep a CPU copy of the best weights.
        if val_loss < best_loss:
            best_loss, waited = val_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= settings["patience"]:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, pd.DataFrame(rows_out)


def guesses_from_scores(danger_scores, law_scores, danger_classes, law_classes):
    """Top-1 guess of each head, as lists of one name (the sigmoid keeps the order, so argmax is enough)."""
    danger = [[danger_classes[i]] for i in danger_scores.argmax(dim=1).tolist()]
    law = [[law_classes[i]] for i in law_scores.argmax(dim=1).tolist()]
    return {"risk_types": danger, "law_names": law}


def best_weighted_setting(caps_csv: Path = REPORTS / "improve_weight_caps.csv"):
    """The best WEIGHTED setting from the cap test on the library's validation part: (name, cap)."""
    table = pd.read_csv(caps_csv)
    weighted = table[table["balanced"]]
    mean = weighted.groupby("setting")["macro_f1_mean_of_both"].mean()
    name = mean.idxmax()
    cap = weighted.loc[weighted["setting"] == name, "cap"].iloc[0]
    return name, (None if pd.isna(cap) else float(cap))


def run(recipe: str = "lp-ft", seeds=(0, 1, 2)):
    """The whole experiment. Saves four tables in reports/ and the new embeddings in data/experiments/."""
    protected = originals_to_protect()
    before = fingerprint(protected)

    library, dev = load_library(), load_dev()
    build_text = TEXT_VERSIONS[V_PLAIN]                      # category + product + description, no risk text
    lib_texts = [build_text(a) for a in library]
    dev_texts = [build_text(a) for a in dev]
    cards = [a["index"] for a in library]
    Y_danger, danger_classes = make_answers(library, "risk_types", cards)
    Y_law, law_classes = make_answers(library, "law_names", cards)
    Yd, Yl = torch.tensor(Y_danger, dtype=torch.float32), torch.tensor(Y_law, dtype=torch.float32)
    train_rows, val_rows = split_rows([a["twin_group"] for a in library])
    print(f"training rows {len(train_rows)} | validation rows {len(val_rows)} | dev {len(dev)}")

    weighted_name, cap = best_weighted_setting()
    runs = [("fine-tuned plain", False, None), (f"fine-tuned {weighted_name}", True, cap)]
    settings = RECIPES[recipe]
    print("recipe:", recipe, "| settings:", runs)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_scores, histories, extra_guesses = [], [], {}
    for name, balanced, max_weight in runs:
        for seed in seeds:
            print(f"\n{name}, seed {seed}", flush=True)
            heads = train_probe(library, balanced, max_weight, seed) if recipe == "lp-ft" else None
            model, tokenizer = build_model(len(danger_classes), len(law_classes), seed=seed, heads_from=heads)
            model, history = finetune(
                model, tokenizer, [lib_texts[i] for i in train_rows], Yd[train_rows], Yl[train_rows],
                [lib_texts[i] for i in val_rows], Yd[val_rows], Yl[val_rows],
                balanced=balanced, max_weight=max_weight, seed=seed, settings=settings)
            history.insert(0, "seed", seed)
            history.insert(0, "method", name)
            histories.append(history)

            # The model's own guesses on dev (scored once).
            d_scores, l_scores = _all_scores(model, tokenizer, dev_texts, device, SETTINGS["max_length"])
            guesses = guesses_from_scores(d_scores, l_scores, danger_classes, law_classes)
            table = scorecard(dev, guesses["risk_types"], guesses["law_names"])
            table.insert(0, "seed", seed)
            table.insert(0, "method", name)
            all_scores.append(table)

            if seed == seeds[0]:
                extra_guesses[name] = guesses
                # Re-embed the library and dev with the fine-tuned encoder, save them, and run the vote on them.
                lib_numbers = embed_with(model, tokenizer, lib_texts, device)
                dev_numbers = embed_with(model, tokenizer, dev_texts, device)
                folder = EXPERIMENT_DIR / name.replace(" ", "_").replace(",", "")
                folder.mkdir(parents=True, exist_ok=True)
                np.save(folder / "library.npy", lib_numbers)
                np.save(folder / "dev.npy", dev_numbers)
                with open(folder / "library_cards.json", "w") as f:
                    json.dump(cards, f)
                neighbours, _ = top_k_neighbours(dev_numbers, lib_numbers, cards, k=5)
                vote_name = f"vote on {name} numbers"
                extra_guesses[vote_name] = {label: vote_guesses(neighbours, library, label) for label in ("risk_types", "law_names")}
                table = scorecard(dev, extra_guesses[vote_name]["risk_types"], extra_guesses[vote_name]["law_names"])
                table.insert(0, "seed", seed)
                table.insert(0, "method", vote_name)
                all_scores.append(table)

            # Free the GPU before the next run.
            del model
            torch.cuda.empty_cache()

    # The frozen methods, for comparison (the same scorecard).
    frozen = collect_guesses(library, dev)
    for name in (VOTE, "classifier balanced", "network plain"):
        table = scorecard(dev, frozen[name]["risk_types"], frozen[name]["law_names"])
        table.insert(0, "seed", 0)
        table.insert(0, "method", name)
        all_scores.append(table)
    scores = pd.concat(all_scores, ignore_index=True)
    scores.round(4).to_csv(REPORTS / "finetune_scores.csv", index=False)
    pd.concat(histories, ignore_index=True).round(4).to_csv(REPORTS / "finetune_history.csv", index=False)

    # Comparisons with 95% intervals (seed 0 of each fine-tuned run).
    comparisons = []
    for name in extra_guesses:
        for other in (VOTE, "classifier balanced", "network plain"):
            table = compare_methods(dev, frozen[other], extra_guesses[name])
            table = table.rename(columns={"vote": "other", "classifier": "challenger_score"})
            table.insert(0, "against", other)
            table.insert(0, "challenger", name)
            comparisons.append(table)
    compare = pd.concat(comparisons, ignore_index=True)
    compare.round(4).to_csv(REPORTS / "finetune_vs_others.csv", index=False)

    after = fingerprint(protected)
    print("\noriginals unchanged:", before == after)
    for key in after:
        print(f"  {key}: {before[key]} -> {after[key]}")
    return scores, compare, before == after


def compare_recipes(seed: int = 0) -> pd.DataFrame:
    """Both recipes (plain, one seed) scored on the library's validation part ONLY. Dev is not read.

    Also gives the frozen S5 network's validation score as the line to beat. The winner is the
    recipe with the best mean of (danger macro-F1 + law macro-F1) / 2 at its best epoch.
    """
    library = load_library()
    build_text = TEXT_VERSIONS[V_PLAIN]
    texts = [build_text(a) for a in library]
    cards = [a["index"] for a in library]
    Y_danger, danger_classes = make_answers(library, "risk_types", cards)
    Y_law, law_classes = make_answers(library, "law_names", cards)
    Yd, Yl = torch.tensor(Y_danger, dtype=torch.float32), torch.tensor(Y_law, dtype=torch.float32)
    train_rows, val_rows = split_rows([a["twin_group"] for a in library])

    histories = []
    for recipe in RECIPES:
        print(f"\nrecipe: {recipe}", flush=True)
        heads = train_probe(library, seed=seed) if recipe == "lp-ft" else None
        model, tokenizer = build_model(len(danger_classes), len(law_classes), seed=seed, heads_from=heads)
        _, history = finetune(model, tokenizer, [texts[i] for i in train_rows], Yd[train_rows], Yl[train_rows],
                              [texts[i] for i in val_rows], Yd[val_rows], Yl[val_rows], seed=seed, settings=RECIPES[recipe])
        history.insert(0, "recipe", recipe)
        histories.append(history)
        del model
        torch.cuda.empty_cache()
    result = pd.concat(histories, ignore_index=True)
    result.round(4).to_csv(REPORTS / "finetune_recipes.csv", index=False)
    return result


def pick_recipe(table: pd.DataFrame) -> str:
    """The recipe whose BEST epoch (lowest validation loss, as early stopping keeps) has the best macro-F1."""
    best_rows = table.loc[table.groupby("recipe")["val_loss"].idxmin()]
    best_rows = best_rows.assign(both=(best_rows["val_danger_macro_f1"] + best_rows["val_law_macro_f1"]) / 2)
    return best_rows.sort_values("both", ascending=False)["recipe"].iloc[0]


if __name__ == "__main__":
    import sys
    pd.set_option("display.width", 230)
    if sys.argv[1:2] == ["compare"]:
        table = compare_recipes()
        print(table.round(4).to_string(index=False))
        print("\nchosen recipe:", pick_recipe(table))
        raise SystemExit
    recipe = sys.argv[2] if len(sys.argv) > 2 else "lp-ft"
    scores, compare, unchanged = run(recipe)
    print("\nScores on dev:")
    print(scores.round(4).to_string(index=False))
    print("\nComparisons (95% interval of the difference):")
    print(compare.round(4).to_string(index=False))
