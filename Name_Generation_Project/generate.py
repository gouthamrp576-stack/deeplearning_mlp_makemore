"""Sample names from a saved CPU checkpoint. No training or MLflow server needed."""
import argparse
from pathlib import Path
import torch
from data_pipeline import ALPHABET
from models import build_model

DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "results" / "best.pt"


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["alphabet"] != ALPHABET:
        raise ValueError("Checkpoint vocabulary does not match this project.")
    model = build_model(checkpoint["spec"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(), checkpoint["spec"]


@torch.no_grad()
def sample_names(model, context, count, seed, temperature, cap=30):
    if temperature <= 0 or not torch.isfinite(torch.tensor(temperature)) or count < 1 or cap < 1:
        raise ValueError("Temperature must be finite and positive; count and cap must be positive.")
    model.eval()
    rng = torch.Generator().manual_seed(seed)
    samples = []
    for _ in range(count):
        window = torch.zeros(1, context, dtype=torch.long)
        letters = []
        for _ in range(cap):
            probs = (model(window)[0] / temperature).softmax(dim=0)
            token = int(torch.multinomial(probs, 1, generator=rng))
            if token == 0:
                break
            letters.append(ALPHABET[token])
            window = torch.cat([window[:, 1:], torch.tensor([[token]])], dim=1)
        samples.append("".join(letters))
    return samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=12)
    args = parser.parse_args()
    model, spec = load_model(args.checkpoint)
    print(f"Model: {spec['name']} | temperature {args.temperature:g} | seed {args.seed}")
    for name in sample_names(model, spec["context"], args.count, args.seed, args.temperature):
        print(name or "[empty]")
