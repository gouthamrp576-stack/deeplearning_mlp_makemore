# Learning to generate names

Character-level language modeling in PyTorch

Lambton College

## Group members

| Student | Student ID |
| --- | --- |
| Karop Dezosa Sebastian | C0968946 |
| Goutham Raju Purushotham | C0960492 |
| Ulviyya Rahimova | C0942109 |

## Research question

How much does remembering more letters improve next-character prediction, and what changes when the hidden layer uses BatchNorm?

## Dataset and task

The supplied Makemore list contains 32,033 rows. Removing 2,539 repeated spellings leaves 29,494 distinct names. Sorting, shuffling with seed 41, and splitting by whole name before making windows keeps each spelling in exactly one split.

| Split | Distinct names | Character targets |
| --- | --- | --- |
| Training | 23,595 | 169,086 |
| Validation | 2,949 | 21,092 |
| Test | 2,950 | 21,150 |

Each target is one of 26 lowercase letters or the boundary token (.). With a three-character context, “ali” yields four examples. The first context is all padding and the final target ends the name.

`... → a     ..a → l     .al → i     ali → .`

## Models and training

The count bigram adds one to each transition count and normalizes each row. The neural bigram learns a row of 27 logits for each previous character. Both see one character of history, which makes them a baseline for measuring the value of a longer context.

The MLP concatenates 16-dimensional character embeddings, applies a learned linear map, tanh across 96 hidden units, and an output map to 27 logits. The BatchNorm versions normalize the hidden inputs before tanh and learn a scale and shift for each hidden unit.

The neural models use mean cross entropy, PyTorch autograd and an explicit SGD update on batches of 128 for 5,000 steps. The bigram starts at learning rate 12 and the MLPs at 0.20. Each rate drops to one quarter after step 3,750. Full-split losses are recorded every 500 steps.

MLflow records each run’s settings, loss curves, selected checkpoint step and diagnostic metrics.

## Model comparison

Mean negative log-likelihood (NLL) measures how much probability a model gives the actual next character, including the stop token. A lower value is better. For each run, the table reports the checkpoint with the lowest validation NLL.

| Model | Weights¹ | Step | Train NLL | Val. NLL |
| --- | --- | --- | --- | --- |
| Count bigram | 0 | Fitted | 2.4545 | 2.4523 |
| Neural bigram | 729 | 4,500 | 2.4602 | 2.4566 |
| MLP · 3 characters | 7,755 | 5,000 | 2.1809 | 2.1898 |
| MLP · 3 + BatchNorm | 7,851 | 5,000 | 2.1824 | 2.1917 |
| MLP · 5 + BatchNorm | 10,923 | 5,000 | 2.1208 | 2.1328 |

¹ Trainable scalars, including biases. The count baseline stores a 27 × 27 table of fitted counts.

## Learning over 5,000 updates

[Training and validation loss curves, page 2 of the accompanying PDF](Name_Generation_Report_Three_Members.pdf)

The plain three-character MLP reduced validation NLL from 2.4523 to 2.1898 relative to counts. At the same context, BatchNorm reached 2.1917, a small increase of 0.0020. The two bigrams scored similarly because both condition on just the previous character.

The five-character BatchNorm model had the lowest validation NLL (2.1328). Its held-out test NLL was 2.1552 and its perplexity was 8.63. Only this validation-selected checkpoint was scored on the test split.

## Why initialization matters

On a fixed batch of 256 training contexts, multiplying the initial hidden weights of the plain MLP by five raised tanh saturation (|h| > 0.99) from 0.77% to 60.27%. The hidden-weight gradient norm fell from 0.0490 to 0.0208. Near ±1, the tanh derivative 1 − h² approaches zero.

At the selected three-character checkpoints, BatchNorm reduced saturation on this probe from 11.02% to 4.44%. Its validation NLL was slightly higher. During generation, the implementation uses saved running means and variances so it can predict from a single context.

## What the samples sound like

First six consecutive draws per model, with seed 12 and temperature 1.0.

| Model | Generated names in draw order |
| --- | --- |
| Count bigram | b   ·   myayarah   ·   jenar   ·   sh   ·   arn   ·   d |
| MLP · 5 + BatchNorm | bnovamarah   ·   jenel   ·   shaymu   ·   diton   ·   emlurgest   ·   cariplea |

The baseline produced two single letters in six draws. The selected MLP generated longer strings, including “jenel” and “shaymu”. These examples illustrate output quality. A single seed, one names list and the larger five-character weight matrix limit how broadly the comparison applies.

## Group contributions

| Member | Completed contribution | Evidence |
| --- | --- | --- |
| Karop Dezosa Sebastian | Reviewed the project files and verified the completed work. | File review and verification confirmed by the group. |
| Goutham Raju Purushotham | Independently ran all notebook cells on his computer. | In section 5, the saved model loaded and generated sample names, completing the final demo. |
| Ulviyya Rahimova | Ran the full notebook, including the backpropagation checks. | In section 3, the manually calculated gradients for the hidden and output weights both matched PyTorch autograd within tolerance. |

## Sources and acknowledgment

- [Andrej Karpathy · Makemore lessons 1–3](https://karpathy.ai/zero-to-hero.html)
- [Makemore names dataset and upstream license](https://github.com/karpathy/makemore)
- [MLflow Tracking · Experiment logging](https://mlflow.org/docs/latest/ml/tracking/quickstart/)

ChatGPT assisted with the implementation and report draft.
