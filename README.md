# Makemore: Character-Level Neural Language Modeling

## Project Overview

This project presents a from-scratch implementation of character-level language models inspired by Andrej Karpathy's Makemore tutorial series.

The project investigates the evolution of language modeling from simple statistical character transitions to neural networks incorporating trainable embeddings, multi-character context windows, improved weight initialization, and Batch Normalization.

All neural network architectures were implemented using PyTorch tensor operations, automatic differentiation, and manual gradient descent. MLflow was integrated for systematic experiment tracking, model comparison, and artifact management.

The trained models generate name-like character sequences through autoregressive sampling.

## Team Members

| Student Name | Student ID |
|---|---|
| Ulviyya Rahimova | C0942109 |
| Goutham Raju Purushotham | C0960492 |
| Karop Dezosa Sebastian | C0968946 |

Lambton College — Neural Networks and Deep Learning Semester Project

## Project Objectives

- Implement statistical and neural character-level language models.
- Understand tokenization and character context representation.
- Implement forward propagation and backpropagation.
- Train neural networks using manual gradient descent.
- Investigate weight initialization and activation saturation.
- Implement Batch Normalization from scratch.
- Evaluate model performance using independent dataset partitions.
- Track experiments using MLflow.
- Preserve trained weights, biases, and normalization statistics.
- Demonstrate autoregressive name generation without retraining.

## Dataset

The project uses the names dataset associated with the Makemore tutorial series.

### Dataset Preparation

| Metric | Value |
|---|---:|
| Original name records | 32,033 |
| Duplicate records removed | 2,539 |
| Cleaned unique names | 29,494 |
| Unique letters | 26 |
| Vocabulary size | 27 |
| Random seed | 42 |

The vocabulary consists of lowercase English letters and the special boundary token `.`.

Duplicate names were removed before dataset splitting to prevent exact-name overlap between training, validation, and testing partitions.

### Dataset Distribution

| Dataset | Names | Character Prediction Examples |
|---|---:|---:|
| Training | 23,595 | 169,145 |
| Validation | 2,949 | 21,047 |
| Testing | 2,950 | 21,136 |
| Total | 29,494 | 211,328 |

All dataset integrity and overlap verification checks passed.

## Implemented Models

### 1. Statistical Bigram

A count-based language model that predicts the next character using the immediately preceding character.

Implementation includes:

- Character transition frequency analysis.
- A 27 × 27 transition count matrix.
- Probability normalization.
- Additive smoothing.
- Smoothing hyperparameter experimentation.
- Multinomial sampling.

Eight smoothing configurations were evaluated. Alpha = 0.5 achieved the lowest validation loss.

### 2. Neural Network Bigram

A neural implementation of single-character context language modeling.

Implementation includes:

- One-hot character encoding.
- A trainable 27 × 27 weight matrix.
- Softmax.
- Cross-entropy loss.
- Backpropagation.
- Manual gradient descent.
- L2 regularization.

Trainable parameters: 729.

### 3. Baseline Multilayer Perceptron

The baseline MLP extends character-level prediction by incorporating three preceding characters.

Architecture:

- Context size: 3.
- Embedding dimensions: 10.
- Flattened input features: 30.
- Hidden neurons: 200.
- Activation function: tanh.
- Output classes: 27.
- Trainable parameters: 11,897.

The model was trained for 20,000 iterations using mini-batch gradient descent.

### 4. MLP with Improved Initialization

This model investigates the effect of improved neural network initialization.

The hidden weights were scaled using fan-in and a tanh gain factor. The output weights were scaled to reduce excessive initial prediction confidence.

The architecture retains 11,897 trainable parameters.

This model achieved the strongest predictive performance among all evaluated models.

### 5. MLP with Batch Normalization

Batch Normalization was implemented manually using PyTorch tensor operations.

Implementation includes:

- Mini-batch feature means and variances.
- Numerical stability using epsilon.
- Trainable gamma and beta parameters.
- Running mean and variance.
- Separate training and inference behavior.
- Training-data-based running-statistic calibration.

The architecture contains 12,097 trainable parameters and 400 non-trainable running-statistic values.

## Training Configuration

| Hyperparameter | MLP Configuration |
|---|---|
| Context size | 3 |
| Embedding dimensions | 10 |
| Hidden neurons | 200 |
| Batch size | 64 |
| Training iterations | 20,000 |
| Initial learning rate | 0.1 |
| Final learning rate | 0.01 |
| Learning rate reduction | After step 15,000 |
| Optimizer | Manual mini-batch gradient descent |
| Random seed | 42 |
| Computing device | CPU |

## Final Model Performance

Models were ranked using validation negative log-likelihood. Testing results were reported separately.

| Rank | Model | Validation Loss | Test Loss | Test Accuracy |
|---:|---|---:|---:|---:|
| 1 | Improved MLP | 2.145949 | 2.152673 | 33.16% |
| 2 | BatchNorm MLP | 2.164595 | 2.170934 | 32.56% |
| 3 | Baseline MLP | 2.255499 | 2.262116 | 30.12% |
| 4 | Statistical Bigram | 2.453730 | 2.460031 | 22.72% |
| 5 | Neural Bigram | 2.455050 | 2.461527 | 22.72% |

### Best Performing Model

The improved initialization MLP achieved:

- Validation loss: 2.145949
- Testing loss: 2.152673
- Testing perplexity: 8.607840
- Testing accuracy: 33.16%
- Validation loss reduction over Statistical Bigram: 12.54%

![Final Model Performance](results/final_all_model_performance.png)

## Learning Curve Analysis

Improved initialization significantly reduced excessive initial cross-entropy loss and accelerated early learning.

Both improved MLP architectures achieved lower final validation loss than the baseline MLP.

![Learning Curve Comparison](results/improved_mlp_batchnorm_learning_curves.png)

## Activation and Gradient Analysis

The effect of initialization was evaluated using four controlled configurations.

| Initialization | Initial Loss | Activation Saturation |
|---|---:|---:|
| Baseline | 28.107819 | 64.73% |
| Output Scaled | 3.316182 | 64.73% |
| Hidden Scaled | 23.188475 | 13.79% |
| Improved Initialization | 3.312740 | 13.79% |

![Initialization Comparison](results/initialization_activation_comparison.png)

The final trained activation saturation rates were:

| Model | Saturation |
|---|---:|
| Baseline MLP | 15.32% |
| Improved MLP | 22.14% |
| BatchNorm MLP | 3.19% |

![Final Activation Comparison](results/final_trained_activation_comparison.png)

Batch Normalization achieved the lowest activation saturation, while improved initialization achieved the best predictive performance. This demonstrates that favorable activation statistics do not necessarily guarantee lower predictive loss.

## Name Generation

Each finalized model performed 1,000 generation attempts using multinomial sampling.

| Model | Unique Names | Novelty | Uniqueness |
|---|---:|---:|---:|
| Statistical Bigram | 833 | 90.40% | 83.30% |
| Neural Bigram | 833 | 90.40% | 83.30% |
| Baseline MLP | 981 | 81.20% | 98.10% |
| Improved MLP | 960 | 75.30% | 96.00% |
| BatchNorm MLP | 970 | 77.48% | 97.10% |

Novelty and uniqueness were calculated using non-empty generated sequences. The BatchNorm model produced one empty sequence.

### Example Generated Names

The improved MLP generated examples including:

- Marian
- Grace
- Vika
- Samar
- Aylane
- Aarvin
- Delissa
- Asha
- Kasir
- Keymariha

The demonstration notebook also supports temperature-controlled sampling to adjust generation randomness without retraining.

![Generation Diversity](results/final_generation_diversity.png)

## MLflow Experiment Tracking

MLflow was used with a local SQLite backend to record model parameters, performance metrics, initialization diagnostics, training histories, and model artifacts.

| Experiment | Completed Runs |
|---|---:|
| Makemore-Bigram | 10 |
| Makemore-MLP | 1 |
| Makemore-BatchNorm | 6 |
| Total | 17 |

All 17 experiment runs completed successfully.

### Bigram Experiments

![Bigram MLflow Dashboard](results/bigram_ml_flow_dashboard.png)

### MLP Experiments

![MLP MLflow Dashboard](results/mlp_dashboard.png)

### BatchNorm Experiments

![BatchNorm MLflow Dashboard](results/batchnorm_ml_flow_dashbaord.png)

## Repository Structure

```text
Makemore-Project/
├── 01_Data_Preparation.ipynb
├── 02_Bigram_Model.ipynb
├── 03_MLP_Model.ipynb
├── 04_BatchNorm_Model.ipynb
├── 05_Final_Demonstration.ipynb
├── data/
│   ├── names.txt
│   ├── cleaned_names.txt
│   ├── train_names.txt
│   ├── val_names.txt
│   ├── test_names.txt
│   ├── vocabulary.json
│   └── dataset_config.json
├── models/
│   ├── statistical_bigram.pt
│   ├── neural_bigram.pt
│   ├── mlp_baseline.pt
│   ├── improved_mlp.pt
│   └── batchnorm_mlp.pt
├── experiments/
│   └── mlflow.db
├── mlruns/
├── results/
├── requirements.txt
├── README.md
└── .gitignore
```

The results directory contains evaluation tables, training histories, generated names, diagnostic visualizations, and exported MLflow experiment results.

## Installation

Create and activate a Python environment:

```bash
conda create -n makemore python=3.11
conda activate makemore
```

Install the project dependencies:

```bash
pip install -r requirements.txt
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

## Running the Project

For complete model reproduction, execute the notebooks in numerical order:

| Notebook | Purpose |
|---|---|
| 01_Data_Preparation.ipynb | Dataset cleaning, vocabulary, and splitting |
| 02_Bigram_Model.ipynb | Statistical and neural Bigram models |
| 03_MLP_Model.ipynb | Baseline MLP implementation |
| 04_BatchNorm_Model.ipynb | Improved initialization and BatchNorm experiments |
| 05_Final_Demonstration.ipynb | Saved model inference and name generation |

### Quick Demonstration

To generate names without retraining, open:

```text
05_Final_Demonstration.ipynb
```

Execute the model loading and inference cells.

The demonstration supports model selection, output count, temperature, and generation seed.

Example configuration:

```python
SELECTED_MODEL = "Improved MLP"
NUMBER_OF_NAMES = 20
TEMPERATURE = 0.8
GENERATION_SEED = 123
```

### Launching MLflow

From the project root directory, execute:

```bash
mlflow ui --backend-store-uri sqlite:///experiments/mlflow.db --port 5000
```

Open the dashboard at:

http://127.0.0.1:5000/#/experiments

The exported experiment CSV files, screenshots, and model checkpoints are also available independently of the MLflow dashboard. Existing artifact URIs may require adjustment when the project is transferred to another computer.

## Key Findings

1. Statistical and neural Bigram models achieved similar performance because both use single-character context.
2. Multi-character context and nonlinear hidden representations improved predictive performance.
3. Output weight scaling reduced excessive initial prediction confidence.
4. Fan-in-based hidden weight scaling reduced initial activation saturation.
5. Batch Normalization substantially reduced trained activation saturation.
6. Improved initialization without BatchNorm achieved the lowest validation loss under the tested configuration.
7. MLP architectures produced higher generation uniqueness than Bigram models.
8. Novelty, uniqueness, activation saturation, and predictive loss measure different aspects of model behavior.

## Limitations

- Experiments were conducted using a single random seed.
- MLP architectures use a fixed three-character context.
- Only one hidden-layer configuration was evaluated.
- BatchNorm-specific hyperparameter tuning was not performed.
- Generated name quality was not formally evaluated by human reviewers.
- Execution times include evaluation and experiment-tracking overhead.

## Future Work

Potential extensions include longer context windows, deeper neural networks, alternative learning rate schedules, recurrent architectures, transformer-based models, and additional controlled experiments across multiple random seeds.

## Technologies

- Python
- PyTorch
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Jupyter Notebook
- MLflow
- SQLite
- Git and GitHub

## References

1. Andrej Karpathy — The spelled-out intro to language modeling: building Makemore.

   https://youtu.be/PaCmpygFfXo

2. Andrej Karpathy — Building Makemore Part 2: MLP.

   https://youtu.be/TCH_1BHY58I

3. Andrej Karpathy — Building Makemore Part 3: Activations & Gradients, BatchNorm.

   https://youtu.be/P6sfmUTpUmc

4. Original Makemore repository.

   https://github.com/karpathy/makemore

5. PyTorch Documentation.

   https://pytorch.org/docs/

6. MLflow Documentation.

   https://mlflow.org/docs/

## Conclusion

This project successfully reproduces the foundational character-level language modeling concepts covered in the three required Makemore tutorials.

Five language models were implemented, evaluated, and preserved as reusable checkpoints. All 17 MLflow experiment runs completed successfully.

The improved initialization MLP achieved the strongest predictive performance, while the BatchNorm architecture demonstrated the effectiveness of activation normalization.

The final demonstration supports reproducible name generation using trained model parameters without additional training.

## Group Contributions

### Karop Dezosa Sebastian — C0968946

- Dataset collection and preparation.
- Duplicate removal and dataset integrity verification.
- Character-level tokenization and vocabulary construction.
- Training, validation, and testing dataset preparation.

### Goutham Raju Purushotham — C0960492

- Multilayer Perceptron model implementation.
- Multi-character context window construction.
- Trainable character embeddings.
- Forward propagation and backpropagation.
- Mini-batch gradient descent.
- MLP training, evaluation, and name generation.

### Ulviyya Rahimova — C0942109

- Improved weight initialization experiments.
- Hidden activation saturation analysis.
- Gradient distribution analysis.
- Manual Batch Normalization implementation.
- Running mean and variance management.
- Improved model training and comparative evaluation.

### Full Group

- Statistical and neural Bigram language modeling.
- MLflow experiment tracking and interpretation.
- Comparative model performance analysis.
- Model checkpoint verification.
- Final name generation demonstration.
- Project documentation and report preparation.
- Final presentation.
