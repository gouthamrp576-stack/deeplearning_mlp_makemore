# Character-level name generation

This project studies how much the last one, three, or five letters help predict the next letter of a name. Five models use the same split of the supplied names dataset. The tutorial concepts are reimplemented in Python and PyTorch. Sampling runs on a CPU with the included weights.

## Run the live demo

Unzip the whole project and open a terminal **in the folder containing this README**. These commands use Python 3.11 on Windows. A virtual environment keeps the project dependencies together.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe generate.py --count 10 --seed 12
```

If the launcher is unavailable, use `python -m venv .venv` with a Python 3.11 interpreter. On macOS/Linux, use `python3.11 -m venv .venv` and replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`. The saved-checkpoint demo itself only imports PyTorch and the project modules.

Compare the count baseline with the selected MLP. Change the seed for new draws. Lowering the temperature concentrates probability on the more likely next characters.

```powershell
.\.venv\Scripts\python.exe generate.py --checkpoint results/count_bigram.pt --count 6 --seed 12
.\.venv\Scripts\python.exe generate.py --checkpoint results/best.pt --count 6 --seed 12
.\.venv\Scripts\python.exe generate.py --temperature 0.7 --count 6 --seed 12
```

Generation begins with boundary tokens and stops on the first predicted boundary or at the 30-character cap. A first-step boundary appears as `[empty]`. Examples in the report are consecutive draws at temperature 1.

## Follow one training step

Open **walkthrough.ipynb** to read the executed outputs. To rerun interactively in VS Code or Jupyter, select this project's Python environment as the notebook kernel (install `ipykernel` in it if needed). The walkthrough builds examples from “ali”, checks the probability of one transition, derives two weight gradients by hand, compares them with autograd, then updates the weights and samples from the trained checkpoint.

| Concept | Code to open | What to explain |
| --- | --- | --- |
| Data and boundaries | `data_pipeline.py`, `examples` | A three-letter name supplies four targets, including stop. The split happens before window creation. |
| Two bigrams | `models.py`, `CountBigram` and `NeuralBigram` | One estimates each transition from counts with add-one smoothing. The other learns a row of logits by minimizing cross entropy. |
| Context MLP | `models.py`, `CharacterMLP` | Look up one 16-value embedding per input character, concatenate, mix into 96 hidden units, apply tanh, and produce 27 logits. |
| Backpropagation | `train.py`, `train_one` | Clear old gradients, compute the loss, call `backward()`, then update weights under `no_grad()`. |
| Activations and BatchNorm | `models.py`, `hidden_values`; `train.py`, `probe` | Normalize hidden pre-activations by feature and learn a scale and shift. Training updates running statistics. Evaluation and sampling use those saved statistics. |
| Autoregressive sampling | `generate.py`, `sample_names` | Sample one character from the softmax distribution, append it to the sliding window, and repeat. |

## Train again and inspect MLflow

From this folder, run the same experiment into a fresh output directory. The random seed controls the split, initialization and minibatch sequence. The MLP comparisons share the same sampled target indices. The packaged results use one CPU thread.

```powershell
.\.venv\Scripts\python.exe train.py --out reproduction
.\.venv\Scripts\python.exe generate.py --checkpoint reproduction/best.pt --count 10 --seed 12
```

For a short pipeline check, use `train.py --steps 50 --eval-every 25 --out reproduction_smoke`. The published measurements below come from 5,000 SGD updates. Use a new output folder for each subsequent run.

Open the **included five runs** in the MLflow UI, even before retraining:

```powershell
.\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///results/mlflow.db --port 5000
```

On macOS/Linux use `.venv/bin/mlflow ui --backend-store-uri sqlite:///results/mlflow.db --port 5000`. Open [the local dashboard](http://127.0.0.1:5000), select **Name generation**, and compare `selected_val_nll`. Open the five-character run to see `test_nll` and `test_perplexity`. The series `train_nll` and `val_nll` hold the curves. To inspect a rerun, change the database path to `sqlite:///reproduction/mlflow.db`. The database stores the experiment records. Checkpoint files and figures are distributed beside it in the same folder.

## What is included

| Path | Contents |
| --- | --- |
| `data/names.txt` | Supplied names list. Original upstream license notice is in `data/UPSTREAM_LICENSE.txt`. |
| `results/comparison.csv` | Trainable parameter counts, selected steps, training and validation NLL, MLflow run IDs |
| `results/learning_curves.csv` and `loss_curves.png` | Full-split losses recorded before training and every 500 updates (counts are fitted once) |
| `results/diagnostics.csv` | Saturation, pre-activation spread, gradient measurements and probe loss at initialization and the selected checkpoint |
| `results/samples.json` | First ten consecutive generated names for every model |
| `results/*.pt` | One CPU checkpoint per model, plus `best.pt`, a copy of the validation winner. Checkpoints store model configuration, alphabet, step and state dictionary, including learned weights/biases or count statistics. |
| `results/experiment.json` and `mlflow.db` | Split sizes, normalized dataset hash, exact software versions, held-out metrics and MLflow records |
| `report/Name_Generation_Report.pdf` and `report/Report.md` | Three-page report with editable contribution fields and a plain-text source for revision |

## Results to understand

The file contains 32,033 rows and 29,494 distinct spellings. Deduplication prevents the same spelling from appearing in multiple splits. Results are averaged per predicted character, including the stop token. Lower negative log-likelihood (NLL) is better. A uniform prediction over 27 symbols has NLL about 3.296 nats.

| Model | Validation NLL | Best update |
| --- | ---: | ---: |
| Count bigram | 2.4523 | Fitted counts |
| Neural bigram | 2.4566 | 4,500 |
| Three-character MLP | 2.1898 | 5,000 |
| Three-character MLP + BatchNorm | 2.1917 | 5,000 |
| Five-character MLP + BatchNorm | **2.1328** | **5,000** |

The validation winner achieved test NLL **2.1552** and perplexity **8.63**. At context three, BatchNorm reduced saturation on the diagnostic batch and produced a very similar, slightly higher validation loss. The five-character variant also has a larger input weight matrix. The fixed seed and parameter difference limit what this single experiment establishes.

## Class check-in and demo

**Five-minute check-in, December 1.** Show the “ali” transformation (1 minute), compare the fitted and learned bigram (1 minute), explain the MLP forward pass and the two gradient checks (2 minutes), then show a saved sample and validation score (1 minute).

**Ten-minute presentation, December 8.** Spend 1 minute on the question and data, 2 on bigrams and the MLP, 2 on backpropagation and the saturation experiment, 2 comparing MLflow runs and the held-out result, 2 generating names live, and 1 on limits and actual contributions. Rehearse the sampling commands after installing the environment.

Before submitting, enter each confirmed member's actual work and evidence on page 3 of the PDF. Blank fields are editable in a PDF reader. Save a filled copy and update the Markdown report to match. The supplied brief calls for three students. Ulviyya Rahimova and Goutham Raju Purushotham are the two names confirmed so far. The coding brief covers videos 1–3; the individual quiz in the brief covers five videos.

## Credits

Andrej Karpathy's [Makemore lessons](https://karpathy.ai/zero-to-hero.html) inspired the progression from bigrams to an MLP and BatchNorm. The attached `names.txt` comes from the [Makemore project](https://github.com/karpathy/makemore), which credits the U.S. Social Security Administration's 2018 names data. The tutorial notebooks and upstream training script served as reference materials. This worked implementation and report were prepared with ChatGPT assistance for the team to run, review and adapt.

- [Part 1 · Bigrams](https://youtu.be/PaCmpygFfXo)
- [Part 2 · MLP](https://youtu.be/TCH_1BHY58I)
- [Part 3 · Activations, gradients and BatchNorm](https://youtu.be/P6sfmUTpUmc)
- [PyTorch autograd tutorial](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html)
- [MLflow Tracking quickstart](https://mlflow.org/docs/latest/ml/tracking/quickstart/)
