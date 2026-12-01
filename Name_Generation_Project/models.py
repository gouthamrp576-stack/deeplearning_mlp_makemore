"""A count table, a learned bigram and a feedforward character model."""
import math
import torch
from torch import nn
from data_pipeline import ALPHABET

VOCAB = len(ALPHABET)


class CountBigram(nn.Module):
    """Add-one smoothed counts. Cross entropy accepts their logarithms as logits."""
    def __init__(self):
        super().__init__()
        self.register_buffer("log_counts", torch.zeros(VOCAB, VOCAB))

    def fit(self, inputs, targets):
        pair_ids = VOCAB * inputs[:, -1] + targets
        counts = torch.bincount(pair_ids, minlength=VOCAB ** 2).reshape(VOCAB, VOCAB)
        self.log_counts.copy_((counts + 1).float().log())

    def forward(self, inputs):
        return self.log_counts[inputs[:, -1]]


class NeuralBigram(nn.Module):
    def __init__(self):
        super().__init__()
        self.transition = nn.Parameter(torch.zeros(VOCAB, VOCAB))

    def forward(self, inputs):
        # Indexing one row is equivalent to multiplying a one-hot input by the table.
        return self.transition[inputs[:, -1]]


class CharacterMLP(nn.Module):
    def __init__(self, context, embedding, hidden, batchnorm):
        super().__init__()
        fan_in = context * embedding
        self.embedding = nn.Parameter(torch.randn(VOCAB, embedding))
        self.w_hidden = nn.Parameter(torch.randn(fan_in, hidden) / math.sqrt(fan_in))
        self.w_out = nn.Parameter(torch.randn(hidden, VOCAB) * (0.1 / math.sqrt(hidden)))
        self.b_out = nn.Parameter(torch.zeros(VOCAB))
        self.batchnorm = batchnorm
        if batchnorm:
            self.gain = nn.Parameter(torch.ones(hidden))
            self.shift = nn.Parameter(torch.zeros(hidden))
            self.register_buffer("running_mean", torch.zeros(hidden))
            self.register_buffer("running_var", torch.ones(hidden))
        else:
            self.b_hidden = nn.Parameter(torch.zeros(hidden))

    def hidden_values(self, inputs):
        features = self.embedding[inputs].flatten(start_dim=1)
        raw = features @ self.w_hidden
        if self.batchnorm:
            if self.training:
                mean = raw.mean(dim=0)
                variance = raw.var(dim=0, unbiased=False)
                # Running variance estimates population variance for later inference.
                with torch.no_grad():
                    self.running_mean.lerp_(mean.detach(), 0.05)
                    self.running_var.lerp_(raw.detach().var(dim=0, unbiased=True), 0.05)
            else:
                mean, variance = self.running_mean, self.running_var
            pre_tanh = (raw - mean) * torch.rsqrt(variance + 1e-5) * self.gain + self.shift
        else:
            pre_tanh = raw + self.b_hidden
        return pre_tanh, torch.tanh(pre_tanh)

    def forward(self, inputs):
        _, hidden = self.hidden_values(inputs)
        return hidden @ self.w_out + self.b_out


def build_model(spec):
    if spec["kind"] == "counts":
        return CountBigram()
    if spec["kind"] == "neural_bigram":
        return NeuralBigram()
    if spec["kind"] == "mlp":
        return CharacterMLP(spec["context"], spec["embedding"], spec["hidden"], spec["batchnorm"])
    raise ValueError(f"Unknown model kind: {spec['kind']}")
