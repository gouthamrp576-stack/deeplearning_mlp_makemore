"""Build next-character examples from disjoint sets of whole names."""
from pathlib import Path
import random
import torch

# ID zero means left padding before the first letter and stop after the last.
ALPHABET = ".abcdefghijklmnopqrstuvwxyz"
LETTER_ID = {letter: i for i, letter in enumerate(ALPHABET)}
DEFAULT_DATA = Path(__file__).resolve().parent / "data" / "names.txt"


def split_names(path, seed):
    rows = [s.strip().lower() for s in Path(path).read_text(encoding="utf-8").splitlines() if s.strip()]
    if any(not name.isascii() or not name.isalpha() for name in rows):
        raise ValueError("Use one name per line, with letters A-Z only.")
    names = sorted(set(rows))
    if len(names) < 10:
        raise ValueError("Provide at least ten distinct names for an 80/10/10 split.")
    random.Random(seed).shuffle(names)
    train_end, val_end = len(names) * 8 // 10, len(names) * 9 // 10
    return {"train": names[:train_end], "val": names[train_end:val_end], "test": names[val_end:]}


def examples(names, context):
    """A name of length L contributes L + 1 targets, including stop."""
    inputs, targets = [], []
    for name in names:
        tokens = [0] * context + [LETTER_ID[c] for c in name] + [0]
        for pos in range(context, len(tokens)):
            inputs.append(tokens[pos - context:pos])
            targets.append(tokens[pos])
    return torch.tensor(inputs, dtype=torch.long), torch.tensor(targets, dtype=torch.long)
