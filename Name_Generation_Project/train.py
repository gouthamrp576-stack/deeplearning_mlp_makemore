"""Train the project models, record MLflow runs, and select a checkpoint on validation loss."""
import argparse
import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import torch
from torch.nn import functional as F

from data_pipeline import ALPHABET, DEFAULT_DATA, examples, split_names
from generate import load_model, sample_names
from models import build_model

EXPERIMENT = "Name generation"
ROOT = Path(__file__).resolve().parent


def configurations():
    common = {"kind": "mlp", "embedding": 16, "hidden": 96, "lr": 0.20}
    return [
        {"name": "count_bigram", "kind": "counts", "context": 1},
        {"name": "neural_bigram", "kind": "neural_bigram", "context": 1, "lr": 12.0},
        dict(common, name="mlp_3", context=3, batchnorm=False),
        dict(common, name="mlp_3_bn", context=3, batchnorm=True),
        dict(common, name="mlp_5_bn", context=5, batchnorm=True),
    ]


@torch.no_grad()
def average_nll(model, dataset):
    """Sum cross entropy over tokens, then divide once. The last batch can be shorter."""
    model.eval()
    inputs, targets = dataset
    total = 0.0
    for x, y in zip(inputs.split(4096), targets.split(4096)):
        total += F.cross_entropy(model(x), y, reduction="sum").item()
    return total / len(targets)


def probe(model, batch, scale=1.0):
    """Use a copy so diagnostic batch statistics and gradients cannot affect training."""
    trial = copy.deepcopy(model).train()
    with torch.no_grad():
        trial.w_hidden.mul_(scale)
    x, y = batch
    pre, hidden = trial.hidden_values(x)
    logits = hidden @ trial.w_out + trial.b_out
    loss = F.cross_entropy(logits, y)
    dpre, dw = torch.autograd.grad(loss, (pre, trial.w_hidden))
    return {
        "pre_tanh_std": pre.std().item(),
        "saturated_pct": 100 * (hidden.abs() > 0.99).float().mean().item(),
        "pre_grad_rms": dpre.square().mean().sqrt().item(),
        "hidden_weight_grad_norm": dw.norm().item(),
        "probe_nll": loss.item(),
    }


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_checkpoint(path, model, spec, step):
    torch.save({"spec": spec, "alphabet": ALPHABET, "step": step, "state_dict": model.state_dict()}, path)


def train_one(spec, datasets, args, out, history, diagnostics):
    torch.manual_seed(args.seed)
    model = build_model(spec)
    batch_rng = torch.Generator().manual_seed(args.seed + 1)
    train_x, train_y = datasets["train"]
    name = spec["name"]
    checkpoint_path = out / (name + ".pt")
    batches = args.steps if spec["kind"] != "counts" else 0
    if spec["kind"] == "counts":
        model.fit(train_x, train_y)
    best_val = math.inf
    best_step = 0
    best_train = None
    if spec["kind"] == "mlp":
        probe_rng = torch.Generator().manual_seed(args.seed + 2)
        indices = torch.randint(len(train_y), (256,), generator=probe_rng)
        fixed_batch = train_x[indices], train_y[indices]
        def record_probe(stage, target, scale=1.0):
            metrics = probe(target, fixed_batch, scale)
            diagnostics.append({"model": name, "stage": stage, **metrics})
            mlflow.log_metrics({stage + "_" + k: v for k, v in metrics.items()})
        record_probe("initial", model)
        if name == "mlp_3":
            record_probe("initial_5x_weights", model, 5.0)

    for step in range(batches + 1):
        if step:
            model.train()
            ids = torch.randint(len(train_y), (args.batch_size,), generator=batch_rng)
            model.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(train_x[ids]), train_y[ids])
            loss.backward()
            lr = spec["lr"] * (1.0 if step <= 3 * batches // 4 else 0.25)
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.add_(parameter.grad, alpha=-lr)
        if step % args.eval_every == 0 or step == batches:
            train_nll = average_nll(model, datasets["train"])
            val_nll = average_nll(model, datasets["val"])
            values = {"train_nll": train_nll, "val_nll": val_nll}
            history.append({"model": name, "step": step, **values})
            mlflow.log_metrics(values, step=step)
            if val_nll < best_val:
                best_val, best_train, best_step = val_nll, train_nll, step
                save_checkpoint(checkpoint_path, model, spec, step)

    restored, _ = load_model(checkpoint_path)
    if spec["kind"] == "mlp":
        record_probe("selected", restored)
    mlflow.log_metrics({"selected_val_nll": best_val, "selected_train_nll": best_train,
                        "selected_step": best_step})
    draws = sample_names(restored, spec["context"], 10, args.sample_seed, 1.0)
    return {"model": name, "parameters": sum(p.numel() for p in model.parameters()),
            "best_step": best_step, "train_nll": best_train, "val_nll": best_val,
            "run_id": mlflow.active_run().info.run_id}, draws


def draw_curves(history, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.6), sharex=True)
    keys = {"neural_bigram": ("Neural bigram", "#6e788a"), "mlp_3": ("MLP, 3", "#b45309"),
            "mlp_3_bn": ("MLP, 3 + BN", "#2164a3"), "mlp_5_bn": ("MLP, 5 + BN", "#087b70")}
    for ax, field, title in [(left, "train_nll", "Training names"), (right, "val_nll", "Validation names")]:
        for model, (label, color) in keys.items():
            rows = [row for row in history if row["model"] == model]
            ax.plot([r["step"] for r in rows], [r[field] for r in rows], label=label, color=color, lw=1.8)
        base = next(r[field] for r in history if r["model"] == "count_bigram")
        ax.axhline(base, label="Count bigram", color="#3c4348", ls=":", lw=1.3)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("SGD updates")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    left.set_ylabel("Mean character NLL (nats)")
    fig.legend(*right.get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=ROOT / "reproduction")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--sample-seed", type=int, default=12)
    args = parser.parse_args()
    if min(args.steps, args.eval_every) < 1 or args.batch_size < 2:
        parser.error("Choose positive steps/eval-every and a batch size of at least two.")
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error("Choose a fresh --out directory to preserve the previous run.")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    splits = split_names(args.data, args.seed)
    data_hash = hashlib.sha256(("\n".join(args.data.read_text(encoding="utf-8").splitlines())).encode()).hexdigest()
    tracking_uri = "sqlite:///" + (out / "mlflow.db").as_posix()
    mlflow.set_tracking_uri(tracking_uri)
    # All portable model files live beside the database; track their relative filenames.
    experiment_id = mlflow.create_experiment(EXPERIMENT, artifact_location="mlflow-artifacts:/name-generation")
    history, diagnostics, summary, samples = [], [], [], {}
    specs = configurations()
    lengths = {k: {"names": len(v), "targets": sum(len(n) + 1 for n in v)} for k, v in splits.items()}
    for spec in specs:
        datasets = {s: examples(splits[s], spec["context"]) for s in ("train", "val")}
        with mlflow.start_run(experiment_id=experiment_id, run_name=spec["name"]):
            counts = spec["kind"] == "counts"
            mlflow.log_params({**spec, "seed": args.seed, "sample_seed": args.sample_seed,
                               "steps": 0 if counts else args.steps, "batch": 0 if counts else args.batch_size,
                               "optimizer": "closed-form" if counts else "SGD",
                               "smoothing": 1 if counts else 0, "eval_every": args.eval_every,
                               "dataset_sha256": data_hash, "checkpoint": spec["name"] + ".pt"})
            row, samples[spec["name"]] = train_one(spec, datasets, args, out, history, diagnostics)
            summary.append(row)
            print(f"{row['model']:<15} validation NLL {row['val_nll']:.4f} at step {row['best_step']}", flush=True)

    winner = min(summary, key=lambda row: row["val_nll"])
    shutil.copyfile(out / (winner["model"] + ".pt"), out / "best.pt")
    best_model, best_spec = load_model(out / "best.pt")
    test_nll = average_nll(best_model, examples(splits["test"], best_spec["context"]))
    with mlflow.start_run(run_id=winner["run_id"]):
        mlflow.log_metrics({"test_nll": test_nll, "test_perplexity": math.exp(test_nll)})
    write_csv(out / "comparison.csv", summary)
    write_csv(out / "learning_curves.csv", history)
    write_csv(out / "diagnostics.csv", diagnostics)
    (out / "samples.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")
    metadata = {"split": lengths, "alphabet": ALPHABET, "data_sha256": data_hash, "seed": args.seed,
                "sample_seed": args.sample_seed, "steps": args.steps, "batch_size": args.batch_size,
                "winner": winner["model"], "test_nll": test_nll, "test_perplexity": math.exp(test_nll),
                "python": sys.version.split()[0], "torch": str(torch.__version__), "mlflow": mlflow.__version__}
    (out / "experiment.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    draw_curves(history, out / "loss_curves.png")
    print(f"Winner {winner['model']}: test NLL {test_nll:.4f}; perplexity {math.exp(test_nll):.3f}")


if __name__ == "__main__":
    main()
