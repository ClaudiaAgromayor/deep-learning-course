"""Tag each word of a short maintenance report with a Transformer encoder.

Tags follow the BIO scheme: B- starts an entity, I- continues it, O is anything else.
The reports are made up from templates, so there is nothing to download.
"""
import copy
import math
import random
import re
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from attention import EncoderBlock, sinusoidal

TAGS = ["O", "B-Activity", "I-Activity", "B-Object", "I-Object", "B-State", "I-State"]
ACTIVITIES = ["replace", "inspect", "repair", "clean", "tighten", "lubricate", "check", "remove", "change out"]
OBJECTS = ["bearing", "air filter", "oil seal", "drive belt", "pump", "hydraulic hose", "fan motor",
           "gearbox", "brake pad", "fuel injector", "cooling fan", "valve", "conveyor roller", "alternator"]
STATES = ["leaking", "broken", "worn", "noisy", "loose", "cracked", "blocked", "not working", "overheating"]
PLACES = ["on crusher", "on line two", "at station four", "on truck", "near tank", ""]
TEMPLATES = ["{activity} {object} {place}", "{object} {state} {place}", "{activity} {state} {object}",
             "{state} {object} {activity}", "please {activity} the {object} {place}",
             "{object} is {state} , {activity} it", "{activity} {object} and {object2}"]
SLOT_TYPE = {"activity": "Activity", "object": "Object", "object2": "Object", "state": "State"}

TOKEN = re.compile(r"\w+(?:[-']\w+)*|[^\w\s]")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def make_report(rng: random.Random) -> tuple[list[str], list[str]]:
    words, tags = [], []
    for part in rng.choice(TEMPLATES).split():
        if not part.startswith("{"):
            words.append(part)
            tags.append("O")
            continue
        slot = part[1:-1]
        if slot == "place":
            place = rng.choice(PLACES).split()
            words += place
            tags += ["O"] * len(place)
            continue
        options = {"activity": ACTIVITIES, "state": STATES}.get(slot, OBJECTS)
        entity = rng.choice(options).split()
        words += entity
        kind = SLOT_TYPE[slot]
        tags += [f"B-{kind}"] + [f"I-{kind}"] * (len(entity) - 1)
    return words, tags


def make_vocab(sentences: list[list[str]]) -> dict[str, int]:
    """Built from the training reports only. Ids 0 and 1 are reserved."""
    words = sorted({w for sentence in sentences for w in sentence})
    return {"[PAD]": 0, "[UNK]": 1, **{w: i + 2 for i, w in enumerate(words)}}


def encode(words: list[str], vocab: dict[str, int]) -> torch.Tensor:
    return torch.tensor([vocab.get(w, 1) for w in words], dtype=torch.long)


def make_batch(reports, vocab):
    ids = pad_sequence([encode(w, vocab) for w, _ in reports], batch_first=True, padding_value=0)
    tags = pad_sequence([torch.tensor([TAGS.index(t) for t in tags]) for _, tags in reports],
                        batch_first=True, padding_value=-100)  # -100 is skipped by the loss
    return ids, tags


class Tagger(nn.Module):
    """ids [B, T] -> one score per tag and token [B, T, len(TAGS)]."""

    def __init__(self, vocab_size: int, d: int = 32, heads: int = 4, max_len: int = 64) -> None:
        super().__init__()
        self.d = d
        self.word = nn.Embedding(vocab_size, d, padding_idx=0)
        self.register_buffer("pos", sinusoidal(max_len, d))
        self.block = EncoderBlock(d, heads)
        self.classifier = nn.Linear(d, len(TAGS))

    def forward(self, ids):
        x = self.word(ids) * math.sqrt(self.d) + self.pos[: ids.shape[1]]
        h, weights = self.block(x, (ids != 0)[:, None, None, :])  # hide padding keys
        return self.classifier(h), weights


def spans(tags: list[str]) -> set[tuple[int, int, str]]:
    """BIO tags -> {(start, end, type)}."""
    found, start, kind = set(), None, None
    for i, tag in enumerate(tags + ["O"]):
        if start is not None and tag != f"I-{kind}":
            found.add((start, i, kind))
            start = None
        if tag.startswith("B-"):
            start, kind = i, tag[2:]
    return found


@torch.no_grad()
def entity_f1(model, reports, vocab) -> float:
    """An entity counts only if its type and both ends are right."""
    model.eval()
    hits = predicted_total = gold_total = 0
    for words, tags in reports:
        logits, _ = model(encode(words, vocab)[None])
        predicted = spans([TAGS[i] for i in logits[0].argmax(-1).tolist()])
        gold = spans(tags)
        hits += len(predicted & gold)
        predicted_total += len(predicted)
        gold_total += len(gold)
    precision = hits / max(predicted_total, 1)
    recall = hits / max(gold_total, 1)
    return 2 * precision * recall / max(precision + recall, 1e-9)


def save_figures(model, vocab, history, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(range(1, len(history) + 1), history, marker=".")
    ax.set(xlabel="epoch", ylabel="validation entity F1", ylim=(0, 1.02))
    fig.tight_layout()
    fig.savefig(folder / "tagger-f1.png", dpi=110)
    plt.close(fig)

    texts = ["replace bearing", "inspect bearing"]
    model.eval()
    fig, axes = plt.subplots(1, 2, figsize=(7, 3), layout="constrained")
    for ax, text in zip(axes, texts):
        words = tokenize(text)
        with torch.no_grad():
            _, weights = model(encode(words, vocab)[None])
        matrix = weights[0].mean(0)  # average of the heads
        image = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
        ax.set(xticks=range(len(words)), xticklabels=words, yticks=range(len(words)), yticklabels=words,
               xlabel="key", ylabel="query", title=text)
        for row in range(len(words)):
            for col in range(len(words)):
                value = matrix[row, col].item()
                ax.text(col, row, f"{value:.2f}", ha="center", va="center",
                        color="white" if value > 0.55 else "black")
    fig.colorbar(image, ax=axes, label="attention weight")
    fig.savefig(folder / "tagger-attention.png", dpi=110)
    plt.close(fig)


def main(epochs: int = 15) -> None:
    torch.set_num_threads(min(2, torch.get_num_threads()))  # tiny model: more CPU threads run slower
    torch.manual_seed(17)
    rng = random.Random(17)
    reports = [make_report(rng) for _ in range(600)]
    train, val, test = reports[:400], reports[400:500], reports[500:]
    vocab = make_vocab([words for words, _ in train])
    model = Tagger(len(vocab))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    print("vocabulary:", len(vocab), "| parameters:", sum(p.numel() for p in model.parameters()))

    history, best, best_state = [], -1.0, None
    for epoch in range(1, epochs + 1):
        model.train()
        shuffled = rng.sample(train, len(train))
        for start in range(0, len(shuffled), 32):
            ids, targets = make_batch(shuffled[start:start + 32], vocab)
            logits, _ = model(ids)
            loss = F.cross_entropy(logits.transpose(1, 2), targets, ignore_index=-100)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        score = entity_f1(model, val, vocab)
        history.append(score)
        print(f"epoch {epoch:2d} | loss {loss.item():.3f} | val F1 {score:.3f}")
        if score > best:
            best, best_state = score, copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    print(f"test entity F1: {entity_f1(model, test, vocab):.3f}")
    save_figures(model, vocab, history, Path("images"))


if __name__ == "__main__":
    main()
