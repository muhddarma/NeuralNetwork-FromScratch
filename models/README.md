
# Model Documentation

## NeuralNetwork-FromScratch — Days 1–10

![Implementation](https://img.shields.io/badge/Implementation-NumPy-013243)
![Models](https://img.shields.io/badge/Models-Neural%20Networks-blue)
![Dataset](https://img.shields.io/badge/Dataset-MNIST-orange)
![Verification](https://img.shields.io/badge/Verification-PyTorch-EE4C2C)
![Checkpoint](https://img.shields.io/badge/Checkpoint-JSON%20%7C%20PT-purple)
![Integrity](https://img.shields.io/badge/Integrity-SHA256-blue)
![Research](https://img.shields.io/badge/Research-Days%201--10-success)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

## Overview

This directory contains model parameters, trained neural network checkpoints and model-related research documentation generated throughout the NeuralNetwork-FromScratch project.

The project investigates artificial neural networks from first principles using Python and NumPy.

The research progresses from elementary artificial neurons and perceptrons to complete multilayer neural networks capable of handwritten digit classification.

The primary neural network implementation performs forward propagation, manual backpropagation, optimization and inference without relying on automatic differentiation.

PyTorch is introduced during Day 9 as an independent numerical reference.

The final Day 10 application uses a validation-selected NumPy neural network restored from a verified historical checkpoint.

Model preservation emphasizes:

- Mathematical correctness.
- Transparent architecture documentation.
- Trainable parameter accounting.
- Reproducible initialization.
- Persistent model checkpointing.
- Optimizer state preservation.
- Validation-based model selection.
- Independent numerical verification.
- Historical model restoration.
- SHA-256 fingerprint verification.
- Standalone application inference.
- Transparent reporting of model limitations.

---

## Table of Contents

- [Model Directory Structure](#model-directory-structure)
- [Model Development Roadmap](#model-development-roadmap)
- [Model Implementation Principles](#model-implementation-principles)
- [Day 1 — Artificial Neurons and Perceptrons](#day-1--artificial-neurons-and-perceptrons)
- [Day 2 — Multilayer Forward Propagation](#day-2--multilayer-forward-propagation)
- [Day 3 — Loss Functions and Gradient Verification](#day-3--loss-functions-and-gradient-verification)
- [Day 4 — Manual Backpropagation](#day-4--manual-backpropagation)
- [Day 5 — Optimization Models](#day-5--optimization-models)
- [Day 6 — Complete Trainable Neural Network](#day-6--complete-trainable-neural-network)
- [Day 7 — MNIST Classification Model](#day-7--mnist-classification-model)
- [Day 8 — Hyperparameter Tuning and Regularized Models](#day-8--hyperparameter-tuning-and-regularized-models)
- [Day 9 — NumPy and PyTorch Comparison Models](#day-9--numpy-and-pytorch-comparison-models)
- [Day 10 — Final Application Model](#day-10--final-application-model)
- [Architecture and Parameter Accounting](#architecture-and-parameter-accounting)
- [Parameter Initialization](#parameter-initialization)
- [Optimization and Regularization](#optimization-and-regularization)
- [Checkpoint Documentation](#checkpoint-documentation)
- [Model Restoration](#model-restoration)
- [Programmatic Inference](#programmatic-inference)
- [Model Evaluation](#model-evaluation)
- [Model Integrity Verification](#model-integrity-verification)
- [Final Model Card](#final-model-card)
- [Model Limitations](#model-limitations)
- [Future Model Research](#future-model-research)
- [References](#references)
- [Author](#author)

---

## Model Directory Structure

    models/
    |
    |-- day01_perceptron_parameters.json
    |
    |-- day02_untrained_network_parameters.json
    |
    |-- day04_untrained_network_parameters.json
    |
    |-- day05_trained_optimizer_models.json
    |
    |-- day06_best_model_checkpoint.json
    |
    |-- day07_mnist_best_checkpoint.json
    |
    |-- day08_selected_model_checkpoint.json
    |
    |-- day09_numpy_comparison_checkpoint.json
    |
    |-- day09_pytorch_comparison_checkpoint.pt
    |
    |-- day10_application_model.json
    |
    `-- README.md

Additional model-related artifacts may be preserved within the original research archives and corresponding experimental directories.

The principal model files follow the historical repository publication structure.

The original artifact manifests remain the authoritative inventories of exported model files.

### Model File Inventory

| Model File | Research Day | Purpose |
|---|---:|---|
| day01_perceptron_parameters.json | 1 | Elementary perceptron parameters |
| day02_untrained_network_parameters.json | 2 | Initial multilayer network parameters |
| day04_untrained_network_parameters.json | 4 | Manual backpropagation reference parameters |
| day05_trained_optimizer_models.json | 5 | Trained optimization experiment models |
| day06_best_model_checkpoint.json | 6 | Selected synthetic classification model |
| day07_mnist_best_checkpoint.json | 7 | Selected full-dataset MNIST model |
| day08_selected_model_checkpoint.json | 8 | Validation-selected regularization-capable model |
| day09_numpy_comparison_checkpoint.json | 9 | Trained NumPy comparison model |
| day09_pytorch_comparison_checkpoint.pt | 9 | Independent PyTorch comparison model |
| day10_application_model.json | 10 | Final validation-selected application checkpoint |

### Model File Categories

| Category | Description |
|---|---|
| Initial parameters | Parameters preserved before complete model training |
| Experimental models | Models used to investigate specific computational questions |
| Trained checkpoints | Model states preserved after training |
| Reference checkpoints | Independent framework comparison models |
| Application checkpoint | Selected model used for standalone inference |

A preserved parameter file should not automatically be interpreted as a fully trained model.

---

## Model Development Roadmap

| Day | Research Milestone | Principal Model Development | Status |
|---|---|---|---|
| 1 | Mathematical Foundations | Artificial neurons and perceptrons | Completed |
| 2 | Activation Functions | Multilayer forward propagation | Completed |
| 3 | Loss Functions | Objective functions and gradient verification | Completed |
| 4 | Backpropagation | Manual analytical parameter gradients | Completed |
| 5 | Optimization | Gradient-based parameter updates | Completed |
| 6 | Complete Neural Network | End-to-end trainable classification model | Completed |
| 7 | MNIST Classification | Full-dataset multiclass neural network | Completed |
| 8 | Hyperparameter Tuning | Regularization-capable neural network | Completed |
| 9 | PyTorch Comparison | Independently verified equivalent models | Completed |
| 10 | Final Application | Validation-selected standalone inference model | Completed |

### Model Development Pipeline

    Artificial neuron
           |
           v
    Perceptron
           |
           v
    Dense neural network layers
           |
           v
    Multilayer forward propagation
           |
           v
    Loss functions
           |
           v
    Numerical gradient checking
           |
           v
    Manual backpropagation
           |
           v
    Gradient-based optimization
           |
           v
    Complete trainable neural network
           |
           v
    MNIST handwritten digit classifier
           |
           v
    Regularization and hyperparameter tuning
           |
           v
    Independent PyTorch verification
           |
           v
    Historical checkpoint restoration
           |
           v
    Final handwritten digit recognition application

---

## Model Implementation Principles

### NumPy-Based Implementation

The primary neural network is implemented directly using NumPy.

The implementation includes:

- Parameter initialization.
- Dense neural network layers.
- Activation functions.
- Forward propagation.
- Loss computation.
- Manual backpropagation.
- Gradient clipping.
- Gradient-based optimization.
- Mini-batch training.
- Early stopping.
- Regularization.
- Model checkpointing.
- Classification evaluation.
- Standalone inference.

### Independent Reference Implementation

PyTorch is used during Day 9 to investigate numerical agreement with an established deep learning framework.

PyTorch is not required for the final application inference workflow.

### Model State

A neural network model is defined by its architecture, trainable parameters and relevant computational configuration.

For a dense layer, trainable parameters consist of:

- Weight matrix.
- Bias vector.

Depending on the model implementation, additional configuration may include:

- Activation functions.
- Dropout rates.
- L2 coefficients.
- Numerical precision.
- Random-number generator state.

### Training State

A complete training checkpoint may contain more information than the neural network parameters alone.

Additional state can include:

- Optimizer configuration.
- Optimizer moment estimates.
- Optimizer update counters.
- Completed training epoch.
- Training history.
- Early stopping state.
- Dataset fingerprints.
- Experimental split fingerprints.
- Research configuration.

Preserving the relevant training state supports model restoration and, where implemented, interrupted training recovery.

---

## Day 1 — Artificial Neurons and Perceptrons

### Research Title

Mathematical Foundations and Artificial Neurons

### Model Objective

Implement the elementary mathematical operations underlying artificial neurons and investigate perceptron classification.

### Artificial Neuron

An artificial neuron computes a weighted combination of its inputs.

$$
z=\sum_{i=1}^{n}w_ix_i+b
$$

The output is obtained through an activation function:

$$
a=f(z)
$$

Where:

- x represents input features.
- w represents trainable weights.
- b represents the bias.
- z represents the weighted input.
- a represents the neuron output.

### Perceptron

A classical perceptron uses a threshold-based decision rule.

$$
\hat{y}=
\begin{cases}
1 & z\geq0\\
0 & z<0
\end{cases}
$$

The perceptron provides a foundational example of linear classification.

### Parameter Accounting

For an artificial neuron with n input features:

$$
P=n+1
$$

The model contains n weights and one bias.

### Research Investigations

- Weighted input calculations.
- Dot products.
- Bias effects.
- Artificial neuron outputs.
- Threshold activation.
- Elementary classification.
- Linear decision boundaries.
- Parameter preservation.

### Preserved Model

[day01_perceptron_parameters.json](day01_perceptron_parameters.json)

The file preserves the elementary perceptron parameters associated with the Day 1 research.

### Model Limitations

A single classical perceptron cannot perfectly represent nonlinear classification relationships such as XOR.

The Day 1 model establishes mathematical foundations rather than large-scale predictive performance.

### Research Evidence

- [Day 1 Notebook](../notebooks/01_mathematical_foundations_and_artificial_neurons.ipynb)
- [Day 1 Experiments](../experiments/mathematical_foundations/)

---

## Day 2 — Multilayer Forward Propagation

### Research Title

Activation Functions and Forward Propagation

### Model Objective

Construct reusable dense neural network layers and investigate multilayer forward computations.

### Dense Layer

For a batch of input samples:

$$
Z=XW+b
$$

The activated output is:

$$
A=f(Z)
$$

### Multilayer Computation

For a network containing multiple dense layers:

$$
A^{[0]}=X
$$

$$
Z^{[l]}=A^{[l-1]}W^{[l]}+b^{[l]}
$$

$$
A^{[l]}=f^{[l]}(Z^{[l]})
$$

Each layer transforms the representation produced by the previous layer.

### Activation Functions

The research investigates nonlinear activation functions including:

- Sigmoid.
- Hyperbolic tangent.
- ReLU.
- Softmax.

### Sigmoid

$$
\sigma(z)=\frac{1}{1+e^{-z}}
$$

### Hyperbolic Tangent

$$
f(z)=\tanh(z)
$$

### ReLU

$$
f(z)=\max(0,z)
$$

### Softmax

$$
p_i=\frac{e^{z_i}}{\sum_{j=1}^{K}e^{z_j}}
$$

Numerically stable softmax subtracts the maximum logit before exponentiation.

### Model Development

Day 2 introduces reusable components supporting:

- Parameter initialization.
- Dense layer transformations.
- Activation functions.
- Multilayer forward propagation.
- Parameter dimension verification.
- Intermediate activation inspection.

### Preserved Model

[day02_untrained_network_parameters.json](day02_untrained_network_parameters.json)

This file preserves initial network parameters used during the forward propagation research.

The model should not be interpreted as a trained classification system.

### Relevant Source Modules

- [activations.py](../src/activations.py)
- [initialization.py](../src/initialization.py)
- [dense.py](../src/dense.py)
- [network.py](../src/network.py)

### Research Evidence

- [Day 2 Notebook](../notebooks/02_activation_functions_and_forward_propagation.ipynb)
- [Day 2 Experiments](../experiments/activation_functions_and_forward_propagation/)

---

## Day 3 — Loss Functions and Gradient Verification

### Research Title

Loss Functions and Numerical Gradient Checking

### Model Objective

Investigate how neural network predictions are evaluated and how analytical gradients can be independently verified.

### Loss Functions

The research investigates:

- Mean squared error.
- Binary cross-entropy.
- Categorical cross-entropy.
- Analytical loss derivatives.
- Numerically stable loss calculations.

### Mean Squared Error

$$
L=\frac{1}{N}\sum_{i=1}^{N}(y_i-\hat{y}_i)^2
$$

### Binary Cross-Entropy

$$
L=-\frac{1}{N}
\sum_{i=1}^{N}
[y_i\log(p_i)+(1-y_i)\log(1-p_i)]
$$

### Categorical Cross-Entropy

$$
L=-\frac{1}{N}
\sum_{i=1}^{N}
\sum_{j=1}^{K}
y_{ij}\log(p_{ij})
$$

### Numerical Gradient Checking

The central finite-difference approximation is:

$$
g_{\text{numerical}}
=
\frac{L(\theta+\epsilon)-L(\theta-\epsilon)}
{2\epsilon}
$$

The numerical gradient is compared against the analytical gradient.

### Absolute Gradient Error

$$
E_{\text{absolute}}
=
|g_{\text{analytical}}-g_{\text{numerical}}|
$$

### Model Development Significance

Day 3 establishes the objective functions and numerical verification procedures required for subsequent model training.

The milestone focuses on mathematical correctness rather than introducing a new final trained checkpoint.

### Relevant Source Modules

- [losses.py](../src/losses.py)
- [gradient_check.py](../src/gradient_check.py)

### Research Evidence

- [Day 3 Notebook](../notebooks/03_loss_functions_and_numerical_gradient_checking.ipynb)
- [Day 3 Experiments](../experiments/loss_functions_and_gradient_checking/)

---

## Day 4 — Manual Backpropagation

### Research Title

Backpropagation from First Principles

### Model Objective

Implement analytical gradient propagation through multilayer neural networks without automatic differentiation.

### Forward Computation

For layer l:

$$
Z^{[l]}=A^{[l-1]}W^{[l]}+b^{[l]}
$$

$$
A^{[l]}=f(Z^{[l]})
$$

### Backward Computation

The chain rule propagates the loss gradient through the network.

$$
dZ^{[l]}=dA^{[l]}\odot f'(Z^{[l]})
$$

$$
dW^{[l]}=(A^{[l-1]})^TdZ^{[l]}
$$

$$
db^{[l]}=\sum_i dZ_i^{[l]}
$$

$$
dA^{[l-1]}=dZ^{[l]}(W^{[l]})^T
$$

Batch averaging is applied consistently according to the implemented loss-gradient convention.

### Model Investigations

- Layer-wise parameter gradients.
- Activation derivatives.
- Weight-gradient dimensions.
- Bias-gradient dimensions.
- Backward gradient propagation.
- Numerical gradient agreement.
- Manual chain rule implementation.

### Preserved Model

[day04_untrained_network_parameters.json](day04_untrained_network_parameters.json)

The file preserves network parameters used during the manual backpropagation investigation.

### Model Development Significance

Day 4 establishes the mechanism through which the neural network computes learning signals for its trainable parameters.

Calculating correct gradients is necessary for gradient-based learning but does not independently guarantee successful optimization.

### Relevant Source Modules

- [activation_backward.py](../src/activation_backward.py)
- [dense.py](../src/dense.py)
- [network.py](../src/network.py)
- [gradient_check.py](../src/gradient_check.py)

### Research Evidence

- [Day 4 Notebook](../notebooks/04_backpropagation_from_first_principles.ipynb)
- [Day 4 Experiments](../experiments/backpropagation_from_first_principles/)

---

## Day 5 — Optimization Models

### Research Title

Gradient Descent and Optimization Algorithms

### Model Objective

Investigate how different gradient-based optimization algorithms update neural network parameters and influence convergence.

### Optimization Investigations

The research includes:

- Gradient descent.
- Momentum-based optimization.
- Adaptive optimization.
- Adam optimization.
- Learning rate sensitivity.
- Gradient clipping.
- Sequential parameter updates.
- Optimizer equation verification.
- Model convergence.
- Trained model restoration.

### Gradient Descent

$$
\theta_{t+1}=\theta_t-\eta g_t
$$

Where:

- θ represents trainable parameters.
- η represents the learning rate.
- g represents the gradient.

### Momentum

A common momentum formulation is:

$$
v_t=\beta v_{t-1}+g_t
$$

$$
\theta_{t+1}=\theta_t-\eta v_t
$$

The exact scaling convention used by the project is documented in the optimizer implementation.

### Adam

Adam maintains moving estimates of the first and second moments of the gradients.

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t
$$

$$
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2
$$

Bias-corrected estimates are calculated as:

$$
\hat{m}_t=\frac{m_t}{1-\beta_1^t}
$$

$$
\hat{v}_t=\frac{v_t}{1-\beta_2^t}
$$

The parameter update is:

$$
\theta_t=
\theta_{t-1}
-\eta\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}
$$

### Gradient Clipping

Global gradient norm clipping limits the magnitude of the combined gradient vector.

$$
\|g\|_2=\sqrt{\sum_i g_i^2}
$$

If the gradient norm exceeds the configured threshold c:

$$
g_{\text{clipped}}=
g\frac{c}{\|g\|_2}
$$

### Preserved Experimental Models

[day05_trained_optimizer_models.json](day05_trained_optimizer_models.json)

The file preserves six trained experimental models associated with the optimizer investigations.

The exact optimizer names, architectures and experimental configurations are recorded in the Day 5 artifacts.

### Model Restoration Verification

The research investigates whether preserved model parameters can reproduce the expected predictions after restoration.

### Reported Research Outputs

| Component | Count |
|---|---:|
| Trained experimental models | 6 |
| Reusable source modules | 9 |
| Passed integrity checks | 29 |
| Verified artifact hashes | 56 |

### Model Interpretation

Optimizer performance depends on the dataset, architecture, initialization, learning rate and number of parameter updates.

The research does not establish that any optimizer is universally superior.

### Relevant Source Modules

- [optimizers.py](../src/optimizers.py)
- [gradient_clipping.py](../src/gradient_clipping.py)

### Research Evidence

- [Optimizer Equation Verification](../experiments/gradient_descent_and_optimization/optimizer_equation_verification.csv)
- [Day 5 Notebook](../notebooks/05_gradient_descent_and_optimization_algorithms.ipynb)
- [Day 5 Experiments](../experiments/gradient_descent_and_optimization/)

---

## Day 6 — Complete Trainable Neural Network

### Research Title

Complete Trainable Multilayer Neural Network

### Model Objective

Integrate the previously implemented neural network components into a reusable end-to-end training system.

### Classification Task

The model investigates a synthetic nonlinear classification problem inspired by XOR.

The purpose is to evaluate whether the implemented multilayer network can learn nonlinear relationships.

### Experimental Dataset

| Partition | Samples |
|---|---:|
| Training | 600 |
| Validation | 150 |
| Test | 150 |
| Total | 900 |

The dataset is preserved in:

[synthetic_xor_day06.csv](../data/synthetic_xor_day06.csv)

### Training Pipeline

    Initialize model parameters
               |
               v
    Select training mini-batch
               |
               v
    Forward propagation
               |
               v
    Compute training loss
               |
               v
    Manual backpropagation
               |
               v
    Gradient clipping
               |
               v
    Optimizer update
               |
               v
    Validation evaluation
               |
               v
    Checkpoint selection
               |
               v
    Early stopping
               |
               v
    Restore selected checkpoint
               |
               v
    Final test evaluation

### Early Stopping

Early stopping monitors validation performance.

Training may terminate when validation loss fails to improve sufficiently over the configured patience interval.

The selected checkpoint is restored before final test evaluation.

### Persistent Checkpointing

The training workflow preserves model parameters and relevant optimizer state.

The restoration experiments investigate whether the recovered model reproduces the expected predictions.

### Model Verification

The research includes:

- Network parameter accounting.
- Training loss verification.
- Validation loss verification.
- Early stopping tests.
- Checkpoint restoration tests.
- Controlled training reproducibility.
- Test prediction accounting.
- Standalone source execution.

### Preserved Model

[day06_best_model_checkpoint.json](day06_best_model_checkpoint.json)

This checkpoint preserves the selected synthetic classification model.

The precise architecture, optimizer configuration and selected epoch are recorded in the checkpoint and Day 6 experimental records.

### Model Development Significance

Day 6 establishes the complete training infrastructure required for subsequent MNIST classification.

Synthetic classification provides a controlled investigation of learning behaviour but does not establish equivalent performance on naturally occurring datasets.

### Relevant Source Modules

- [training.py](../src/training.py)
- [checkpointing.py](../src/checkpointing.py)

### Research Evidence

- [Day 6 Final Integrity Audit](../experiments/complete_trainable_neural_network/day06_final_integrity_audit.csv)
- [Day 6 Notebook](../notebooks/06_complete_trainable_multilayer_neural_network.ipynb)
- [Day 6 Experiments](../experiments/complete_trainable_neural_network/)

---

## Day 7 — MNIST Classification Model

### Research Title

MNIST Handwritten Digit Classification

### Model Objective

Train and evaluate a fully connected NumPy neural network on the MNIST handwritten digit benchmark.

### Model Architecture

    Input Layer
    784 features
          |
          v
    Dense Layer 1
    128 neurons
    ReLU activation
          |
          v
    Dense Layer 2
    64 neurons
    ReLU activation
          |
          v
    Output Layer
    10 neurons
    Softmax probabilities
          |
          v
    Predicted digit: 0–9

The principal architecture is:

    784 → 128 → 64 → 10

### Model Configuration

| Property | Value |
|---|---|
| Model type | Fully connected multilayer neural network |
| Implementation | NumPy |
| Input dimensions | 784 |
| Hidden layer 1 | 128 neurons |
| Hidden layer 2 | 64 neurons |
| Output classes | 10 |
| Hidden activation | ReLU |
| Output probabilities | Softmax |
| Classification objective | Categorical cross-entropy |
| Optimizer | Adam |
| Numerical precision | Float64 |
| Trainable parameters | 109,386 |
| Execution device | CPU |

### Parameter Accounting

| Layer | Weight Shape | Weights | Biases | Total |
|---|---|---:|---:|---:|
| Input to hidden layer 1 | 784 × 128 | 100,352 | 128 | 100,480 |
| Hidden layer 1 to hidden layer 2 | 128 × 64 | 8,192 | 64 | 8,256 |
| Hidden layer 2 to output | 64 × 10 | 640 | 10 | 650 |
| Total | — | 109,184 | 202 | 109,386 |

### Training Dataset

| Partition | Samples |
|---|---:|
| Training | 55,000 |
| Validation | 5,000 |
| Official test | 10,000 |

### Input Representation

Each original MNIST image contains 28 × 28 grayscale pixels.

The image is flattened into a vector containing 784 features.

Pixel values are normalized using:

$$
x_{\text{normalized}}=\frac{x}{255}
$$

### Output Representation

The model produces ten output probabilities.

    [p0, p1, p2, p3, p4, p5, p6, p7, p8, p9]

The predicted digit is:

$$
\hat{y}=\arg\max_k p_k
$$

### Model Selection

Validation loss is monitored during training.

The selected historical checkpoint is restored before final official test evaluation.

### Preserved Model

[day07_mnist_best_checkpoint.json](day07_mnist_best_checkpoint.json)

### Model Evaluation

The model is evaluated using:

- Test accuracy.
- Test cross-entropy.
- Precision.
- Recall.
- Macro F1.
- Weighted F1.
- Confusion matrix.
- Per-digit classification performance.
- Prediction confidence.
- Classification error analysis.

### Research Visualizations

#### Training Convergence

![MNIST Training Loss](../figures/day07_training_validation_loss.png)

#### Training and Validation Accuracy

![MNIST Accuracy](../figures/day07_training_validation_accuracy.png)

#### Classification Performance

![MNIST Confusion Matrix](../figures/day07_test_confusion_matrix.png)

#### Per-Class Performance

![Per-Class Performance](../figures/day07_per_class_performance.png)

### Reported Verification

| Component | Count |
|---|---:|
| Trainable parameters | 109,386 |
| Official test samples | 10,000 |
| Reusable source modules | 13 |
| Passed integrity checks | 41 |
| Verified artifact hashes | 63 |

### Relevant Source Modules

- [network.py](../src/network.py)
- [evaluation.py](../src/evaluation.py)
- [mnist_inference.py](../src/mnist_inference.py)

### Research Evidence

- [Final Test Metrics](../experiments/mnist_handwritten_digit_classification/day07_final_test_metrics.csv)
- [Dataset Documentation](../data/README.md)
- [Day 7 Notebook](../notebooks/07_mnist_handwritten_digit_classification.ipynb)
- [Day 7 Experiments](../experiments/mnist_handwritten_digit_classification/)

---

## Day 8 — Hyperparameter Tuning and Regularized Models

### Research Title

Hyperparameter Tuning and Regularization

### Model Objective

Investigate the effects of learning rate, batch size, network architecture, L2 regularization and inverted dropout on neural network performance.

### Model Implementation

Day 8 introduces a regularization-capable neural network implementation.

The implementation supports:

- Configurable network architecture.
- L2 regularization.
- Inverted dropout.
- Training and evaluation behaviour.
- Regularized gradient computation.
- Persistent checkpointing.
- Random-number generator state preservation.

### Experimental Configuration

| Property | Value |
|---|---|
| Dataset | MNIST |
| Hyperparameter configurations | 12 |
| Tuning training samples | 10,000 |
| Samples per digit | 1,000 |
| Validation samples | 5,000 |
| Tuning epochs per configuration | 5 |
| Total tuning epoch records | 60 |
| Final full training samples | 55,000 |
| Official test samples | 10,000 |
| Optimizer | Adam |
| Principal random seed | 42 |
| Numerical precision | Float64 |
| Model selection criterion | Validation cross-entropy |

### Baseline Architecture

    784 → 128 → 64 → 10

### Narrow Architecture

    784 → 64 → 32 → 10

### Shallow Architecture

    784 → 128 → 10

### Architecture Parameter Comparison

| Architecture | Trainable Parameters |
|---|---:|
| 784–128–64–10 | 109,386 |
| 784–64–32–10 | 52,650 |
| 784–128–10 | 101,770 |

The narrow architecture contains fewer trainable parameters.

The shallow architecture removes one hidden layer.

Differences in parameter count affect model capacity and computational requirements but do not independently establish predictive performance.

### Hyperparameter Configurations

| Trial | Architecture | Learning Rate | Batch Size | Dropout | L2 |
|---|---|---:|---:|---:|---:|
| baseline | 784–128–64–10 | 0.001 | 128 | 0.0 | 0.0 |
| learning_rate_low | 784–128–64–10 | 0.0003 | 128 | 0.0 | 0.0 |
| learning_rate_high | 784–128–64–10 | 0.003 | 128 | 0.0 | 0.0 |
| batch_size_64 | 784–128–64–10 | 0.001 | 64 | 0.0 | 0.0 |
| batch_size_256 | 784–128–64–10 | 0.001 | 256 | 0.0 | 0.0 |
| narrow_network | 784–64–32–10 | 0.001 | 128 | 0.0 | 0.0 |
| shallow_network | 784–128–10 | 0.001 | 128 | 0.0 | 0.0 |
| l2_small | 784–128–64–10 | 0.001 | 128 | 0.0 | 0.0001 |
| l2_medium | 784–128–64–10 | 0.001 | 128 | 0.0 | 0.001 |
| dropout_20 | 784–128–64–10 | 0.001 | 128 | 0.2 | 0.0 |
| dropout_40 | 784–128–64–10 | 0.001 | 128 | 0.4 | 0.0 |
| combined_regularization | 784–128–64–10 | 0.001 | 128 | 0.2 | 0.0001 |

The exported hyperparameter configuration artifact remains the authoritative record of the executed trials.

### L2 Regularization

The regularized objective is:

$$
L_{\text{total}}
=
L_{\text{data}}
+
\frac{\lambda}{2}
\sum_l\|W_l\|_F^2
$$

The corresponding weight gradient is:

$$
\nabla_WL_{\text{total}}
=
\nabla_WL_{\text{data}}+\lambda W
$$

Bias parameters are excluded from the implemented L2 penalty.

### Inverted Dropout

During training:

$$
\tilde{a}=
\frac{m\odot a}{1-p}
$$

Where:

- p represents the dropout probability.
- m represents a Bernoulli mask.
- a represents the original hidden activation.

The scaling preserves the expected activation magnitude.

Dropout is disabled during validation and inference.

### Regularization Verification

The research investigates:

- L2 penalty calculations.
- L2 gradient correctness.
- Numerical gradient agreement.
- Dropout forward computation.
- Dropout backward computation.
- Deterministic inference.
- Random-number generator state restoration.

### Hyperparameter Selection

The twelve configurations are compared using validation loss.

The selected configuration is subsequently trained using the complete historical 55,000-image training partition.

The official test partition is not used directly for hyperparameter ranking.

### Preserved Model

[day08_selected_model_checkpoint.json](day08_selected_model_checkpoint.json)

The checkpoint preserves the selected full-dataset trained model.

The actual selected architecture, learning rate, dropout rate, L2 coefficient and training epoch are recorded in the exported configuration and checkpoint metadata.

### Research Visualizations

#### Hyperparameter Ranking

![Hyperparameter Ranking](../figures/day08_hyperparameter_ranking.png)

#### Architecture Comparison

![Architecture Comparison](../figures/day08_architecture_comparison.png)

#### Regularization Comparison

![Regularization Comparison](../figures/day08_regularization_comparison.png)

#### Generalization Gap

![Generalization Gap](../figures/day08_generalization_gap.png)

### Relevant Source Modules

- [regularization.py](../src/regularization.py)
- [regularized_network.py](../src/regularized_network.py)
- [regularized_training.py](../src/regularized_training.py)

### Research Evidence

- [Hyperparameter Configurations](../experiments/hyperparameter_tuning_and_regularization/day08_hyperparameter_configurations.csv)
- [Hyperparameter Results](../experiments/hyperparameter_tuning_and_regularization/day08_hyperparameter_results.csv)
- [Selected Hyperparameters](../experiments/hyperparameter_tuning_and_regularization/day08_selected_hyperparameters.json)
- [Final Test Metrics](../experiments/hyperparameter_tuning_and_regularization/day08_final_test_metrics.csv)
- [Day 8 Notebook](../notebooks/08_hyperparameter_tuning_and_regularization.ipynb)
- [Day 8 Experiments](../experiments/hyperparameter_tuning_and_regularization/)

---

## Day 9 — NumPy and PyTorch Comparison Models

### Research Title

Independent PyTorch Comparison and Error Analysis

### Model Objective

Investigate the numerical correctness of the independently implemented NumPy neural network using PyTorch as a reference.

### Equivalent Model Architecture

Both principal comparison models use:

    784 → 128 → 64 → 10

### Controlled Model Configuration

| Property | NumPy | PyTorch |
|---|---|---|
| Architecture | 784–128–64–10 | 784–128–64–10 |
| Trainable parameters | 109,386 | 109,386 |
| Initial parameters | Identical | Identical |
| Hidden activation | ReLU | ReLU |
| Training samples | 10,000 | 10,000 |
| Validation samples | 5,000 | 5,000 |
| Official test samples | 10,000 | 10,000 |
| Learning rate | 0.001 | 0.001 |
| Batch size | 128 | 128 |
| Training epochs | 5 | 5 |
| Optimizer | Adam | Adam |
| Beta 1 | 0.9 | 0.9 |
| Beta 2 | 0.999 | 0.999 |
| Adam epsilon | 1e-8 | 1e-8 |
| Gradient clipping norm | 5.0 | 5.0 |
| Dropout during paired training | Disabled | Disabled |
| L2 during paired training | Disabled | Disabled |
| Numerical precision | Float64 | Float64 |
| Device | CPU | CPU |

### Parameter Orientation

NumPy and PyTorch use different weight matrix orientations for dense layers.

For NumPy:

$$
Z=XW+b
$$

For PyTorch linear layers:

$$
Z=XW_{\text{PyTorch}}^T+b
$$

Equivalent parameter transfer therefore requires:

$$
W_{\text{PyTorch}}=W_{\text{NumPy}}^T
$$

### Initial Parameter Verification

The comparison workflow verifies that both implementations begin with identical trainable parameter values after correcting matrix orientation.

This reduces initialization differences as a confounding factor.

### Forward Propagation Verification

The research compares:

- Output logits.
- Softmax probabilities.
- Categorical cross-entropy.

### Backpropagation Verification

The NumPy model calculates gradients manually.

The PyTorch model calculates gradients using automatic differentiation.

The resulting parameter gradients are compared using documented numerical tolerances.

### Numerical Tolerances

| Tolerance | Value |
|---|---:|
| Absolute tolerance | 1e-9 |
| Relative tolerance | 1e-7 |

The principal element-wise comparison criterion is:

$$
|a-b|\leq\text{atol}+\text{rtol}|b|
$$

Gradient clipping uses a separately documented tolerance to accommodate numerical stabilization differences.

### Randomized Gradient Verification

The research includes 80 randomized parameter-gradient comparisons.

These experiments investigate agreement across controlled generated inputs and target values.

### Adam Verification

The custom Adam optimizer is compared against PyTorch Adam through twenty controlled parameter update comparisons.

### Controlled Training

Both models use identical training samples and deterministic batch ordering.

The number of updates per epoch is:

$$
\left\lceil\frac{10000}{128}\right\rceil=79
$$

The total number of updates per implementation is:

$$
79\times5=395
$$

### Classification Comparison

Both trained models are evaluated on the same official MNIST test partition.

The evaluation investigates:

- Test accuracy.
- Test cross-entropy.
- Macro F1.
- Weighted F1.
- Prediction agreement.
- Probability differences.
- Shared classification errors.
- Framework-specific classification errors.

### Numerical Precision Investigation

Day 9 additionally compares Float32 and Float64 inference using equivalent trained PyTorch parameters.

The investigation examines:

- Parameter memory requirements.
- Probability differences.
- Prediction agreement.

This experiment does not establish Float32 training stability.

### Preserved NumPy Model

[day09_numpy_comparison_checkpoint.json](day09_numpy_comparison_checkpoint.json)

### Preserved PyTorch Model

[day09_pytorch_comparison_checkpoint.pt](day09_pytorch_comparison_checkpoint.pt)

The PyTorch checkpoint is retained for independent verification and research comparison.

It is not required by the final application.

### Research Visualizations

#### Forward Propagation Comparison

![Forward Comparison](../figures/day09_forward_comparison.png)

#### Gradient Comparison

![Gradient Comparison](../figures/day09_gradient_comparison.png)

#### Adam Update Comparison

![Adam Comparison](../figures/day09_adam_update_comparison.png)

#### Controlled Training

![Training Loss Comparison](../figures/day09_training_loss_comparison.png)

#### Framework Accuracy Comparison

![Test Accuracy Comparison](../figures/day09_test_accuracy_comparison.png)

### Reported Research Outputs

| Component | Count |
|---|---:|
| Trainable parameters per model | 109,386 |
| Randomized gradient comparisons | 80 |
| Adam update comparisons | 20 |
| Training updates per implementation | 395 |
| Official test samples | 10,000 |
| Reusable source modules | 17 |
| Verified artifact hashes | 73 |

### Relevant Source Module

[pytorch_reference.py](../src/pytorch_reference.py)

### Research Evidence

- [Gradient Comparison](../experiments/pytorch_comparison_and_error_analysis/day09_gradient_comparison.csv)
- [Adam Update Comparison](../experiments/pytorch_comparison_and_error_analysis/day09_adam_update_comparison.csv)
- [Framework Test Metrics](../experiments/pytorch_comparison_and_error_analysis/day09_framework_test_metrics.csv)
- [Prediction Agreement](../experiments/pytorch_comparison_and_error_analysis/day09_prediction_agreement.csv)
- [Model Restoration Verification](../experiments/pytorch_comparison_and_error_analysis/day09_model_restoration_verification.csv)
- [Day 9 Notebook](../notebooks/09_pytorch_comparison_and_error_analysis.ipynb)
- [Day 9 Experiments](../experiments/pytorch_comparison_and_error_analysis/)

### Interpretation

Numerical agreement with PyTorch provides evidence supporting the tested NumPy implementation.

It does not constitute a formal proof of correctness for every possible architecture, parameter configuration or input.

---

## Day 10 — Final Application Model

### Research Title

Final Reproducibility Audit and Handwritten Digit Recognition Application

### Model Objective

Restore historically trained models, reproduce their benchmark results and select a verified neural network for standalone application inference.

### Candidate Models

| Candidate | Research Origin | Training Samples |
|---|---|---:|
| Original MNIST network | Day 7 | 55,000 |
| Selected regularization-capable network | Day 8 | 55,000 |

### Model Selection Methodology

Both candidate checkpoints are restored using the original dataset provenance and historical validation partition.

The candidates are evaluated using validation cross-entropy.

The final model is selected according to:

$$
M^*=
\arg\min_{M\in\{M_7,M_8\}}
L_{\text{validation}}(M)
$$

If both validation losses are exactly equal, the Day 10 implementation uses research day as the secondary sorting criterion.

Official test accuracy is not used directly for candidate ranking.

### Model Selection Pipeline

    Restore Day 7 checkpoint
               |
               v
    Evaluate validation partition
               |
               +-------------------+
                                   |
    Restore Day 8 checkpoint       |
               |                   |
               v                   |
    Evaluate validation partition  |
               |                   |
               +-------------------+
                         |
                         v
              Compare validation loss
                         |
                         v
                Select final model
                         |
                         v
              Reproduce test metrics
                         |
                         v
              Verify model fingerprint
                         |
                         v
                Standalone inference

### Model Selection Visualization

![Application Model Selection](../figures/day10_model_selection_comparison.png)

### Historical Metric Reproduction

Both restored candidate models are evaluated using the original official MNIST test partition.

The reproduction workflow compares:

- Historical test accuracy.
- Reproduced test accuracy.
- Historical test loss.
- Reproduced test loss.
- Historical macro F1.
- Reproduced macro F1.

![Historical Metric Reproduction](../figures/day10_historical_metric_reproduction.png)

### Final Model Checkpoint

[day10_application_model.json](day10_application_model.json)

The final application checkpoint is a verified copy of the selected Day 7 or Day 8 historical checkpoint.

No additional full MNIST training run is performed during Day 10.

The selected checkpoint retains its original trainable parameter values.

### Application Configuration

[application_config.json](../application/application_config.json)

The application configuration records:

- Selected research day.
- Model implementation type.
- Model checkpoint filename.
- Model SHA-256 fingerprint.
- Architecture.
- Trainable parameter count.
- Dataset SHA-256 fingerprint.
- Historical split fingerprint.
- Input dimensions.
- Output classes.
- Benchmark test accuracy.
- Benchmark macro F1.
- Maximum upload size.

The actual selected architecture is determined by the historical validation comparison.

It should not automatically be assumed to be the original Day 7 architecture.

### Final Model Evaluation

The selected application model is evaluated on all 10,000 official MNIST test images.

![Final Confusion Matrix](../figures/day10_final_confusion_matrix.png)

![Final Per-Class Performance](../figures/day10_final_per_class_performance.png)

### Application Model Verification

| Verification | Scope |
|---|---|
| Historical model restoration | Day 7 and Day 8 candidates |
| Final checkpoint identity | SHA-256 comparison |
| Restored probability comparison | 256 test samples |
| Individual inference consistency | 100 samples |
| Transformed-image inference | 10 samples |
| Invalid input handling | 10 tests |
| Image preprocessing | 5 checks |
| Standalone inference | Fresh Python process |
| Streamlit execution | Automated startup test |
| Incorrect fingerprint rejection | Configuration mismatch test |
| Individual inference latency | 30 recorded repetitions |

Inference consistency does not mean that every evaluated prediction is correct.

It establishes agreement with the corresponding reference model outputs.

### Application Predictions

![Application Digit Predictions](../figures/day10_application_digit_predictions.png)

### Application Probability Distribution

![Application Probabilities](../figures/day10_application_probability_distribution.png)

### Application Inference Latency

![Application Inference Latency](../figures/day10_application_inference_latency.png)

### Relevant Source Modules

- [image_preprocessing.py](../src/image_preprocessing.py)
- [application_inference.py](../src/application_inference.py)
- [network.py](../src/network.py)
- [regularized_network.py](../src/regularized_network.py)

### Research Evidence

- [Candidate Validation Comparison](../experiments/final_reproducibility_audit_and_application/day10_candidate_validation_comparison.csv)
- [Model Selection Record](../experiments/final_reproducibility_audit_and_application/day10_application_model_selection.json)
- [Historical Metric Reproduction](../experiments/final_reproducibility_audit_and_application/day10_historical_metric_reproduction.csv)
- [Final Test Metrics](../experiments/final_reproducibility_audit_and_application/day10_final_test_metrics.csv)
- [Model Restoration Verification](../experiments/final_reproducibility_audit_and_application/day10_application_model_restoration.csv)
- [Individual Inference Verification](../experiments/final_reproducibility_audit_and_application/day10_individual_inference_verification.csv)
- [Final Project Summary](../experiments/final_reproducibility_audit_and_application/day10_final_project_summary.json)
- [Day 10 Notebook](../notebooks/10_final_reproducibility_audit_and_application.ipynb)
- [Day 10 Experiments](../experiments/final_reproducibility_audit_and_application/)

---

## Architecture and Parameter Accounting

### General Dense Layer Parameter Formula

For a fully connected layer with n input features and m output neurons:

$$
P=nm+m
$$

The first term represents the weights.

The second term represents the biases.

### Multilayer Network Parameter Formula

For an architecture containing layer widths:

$$
[n_0,n_1,\ldots,n_L]
$$

The total number of trainable parameters is:

$$
P_{\text{total}}
=
\sum_{l=1}^{L}
(n_{l-1}n_l+n_l)
$$

### Principal Architecture

For the architecture:

    784 → 128 → 64 → 10

The total parameter count is:

$$
P=(784\times128+128)
$$

$$
+(128\times64+64)
$$

$$
+(64\times10+10)
$$

$$
P=109386
$$

### Architecture Comparison

| Architecture | Hidden Layers | Hidden Neurons | Parameters |
|---|---:|---:|---:|
| 784–128–64–10 | 2 | 192 | 109,386 |
| 784–64–32–10 | 2 | 96 | 52,650 |
| 784–128–10 | 1 | 128 | 101,770 |

### Parameter Counting Example

```python
def count_parameters(architecture):

    if len(architecture) < 2:
        raise ValueError(
            "At least two layers are required."
        )

    if any(
        not isinstance(width, int) or width <= 0
        for width in architecture
    ):
        raise ValueError(
            "Layer widths must be positive integers."
        )

    return sum(
        input_width * output_width + output_width

        for input_width, output_width in zip(
            architecture[:-1],
            architecture[1:]
        )
    )


architectures = [
    [784, 128, 64, 10],
    [784, 64, 32, 10],
    [784, 128, 10]
]

for architecture in architectures:

    print(
        architecture,
        count_parameters(architecture)
    )
```

Expected parameter counts:

    [784, 128, 64, 10] 109386
    [784, 64, 32, 10] 52650
    [784, 128, 10] 101770

### Parameter Memory Requirements

For a model containing P trainable parameters:

$$
M=P\times B
$$

Where B represents the number of bytes per parameter.

| Precision | Bytes per Parameter |
|---|---:|
| Float64 | 8 |
| Float32 | 4 |
| Float16 | 2 |

For the principal 109,386-parameter architecture:

| Precision | Parameter Bytes | Approximate MiB |
|---|---:|---:|
| Float64 | 875,088 | 0.835 |
| Float32 | 437,544 | 0.417 |
| Float16 | 218,772 | 0.209 |

These values represent raw parameter memory only.

They do not include:

- Model object overhead.
- Intermediate activations.
- Gradients.
- Optimizer state.
- Dataset arrays.
- Serialization metadata.
- Application dependencies.

Float16 memory is presented as a theoretical comparison rather than evidence of completed Float16 training.

### Adam State Memory

Adam typically maintains two additional arrays for each trainable parameter:

- First-moment estimate.
- Second-moment estimate.

For the principal Float64 architecture, the combined raw memory of parameters and two Adam moment arrays is approximately 2.50 MiB.

Additional memory is required during training.

### JSON Checkpoint Size

JSON represents numerical values as text.

Consequently, a JSON checkpoint can occupy substantially more disk space than the corresponding raw NumPy parameter arrays.

A complete checkpoint may also contain optimizer state, metadata and training history.

The actual serialized file size should be obtained from the artifact manifest or filesystem.

---

## Parameter Initialization

Parameter initialization influences the initial behaviour of a neural network and the propagation of activations and gradients.

The project investigates initialization as part of the early neural network research.

### Initialization Objectives

- Establish reproducible initial parameters.
- Avoid identical hidden neuron weights.
- Maintain reasonable activation magnitudes.
- Support stable gradient propagation.
- Enable controlled model comparisons.

### Xavier Initialization

A common Xavier uniform initialization uses:

$$
W\sim U(-a,a)
$$

Where:

$$
a=\sqrt{\frac{6}{n_{\text{in}}+n_{\text{out}}}}
$$

Xavier initialization is commonly associated with activation functions such as sigmoid and tanh.

### He Initialization

A common He normal initialization uses:

$$
W\sim\mathcal{N}
\left(
0,\frac{2}{n_{\text{in}}}
\right)
$$

The second argument represents the variance.

He initialization is commonly used with ReLU-based neural networks.

### Bias Initialization

Biases are commonly initialized to zero.

Randomly initialized weights allow hidden neurons to begin with different parameter values.

### Reproducible Initialization

The project uses documented random seeds during controlled experiments.

The principal seed is 42.

A fixed seed supports reproducibility within compatible implementations and environments.

It does not guarantee identical random-number generation across unrelated numerical libraries.

### Independent Framework Initialization

During Day 9, the NumPy and PyTorch comparison models receive identical transferred initial parameters.

This provides stronger initialization control than independently assigning the same seed to both frameworks.

### Implementation

[initialization.py](../src/initialization.py)

The original source implementation and experimental configurations determine the exact initialization strategy used by each historical model.

---

## Optimization and Regularization

### Optimization Development

| Research Day | Principal Optimization Focus |
|---|---|
| Day 3 | Loss derivatives |
| Day 4 | Manual parameter gradients |
| Day 5 | Optimizer implementation and comparison |
| Day 6 | Complete training pipeline |
| Day 7 | Full-dataset MNIST optimization |
| Day 8 | Hyperparameter and regularization investigation |
| Day 9 | Independent optimizer verification |
| Day 10 | Restored inference without additional training |

### Learning Rate

The learning rate controls the magnitude of parameter updates.

A very small learning rate may produce slow convergence.

A very large learning rate may produce unstable optimization.

The project investigates learning rates through controlled experimental comparisons.

### Mini-Batch Training

Mini-batch training computes gradients using subsets of the training data.

For a training dataset containing N samples and batch size B, retaining the final incomplete batch gives:

$$
U=\left\lceil\frac{N}{B}\right\rceil
$$

Where U represents optimizer updates per epoch.

### Early Stopping

Early stopping monitors validation performance to determine when continued training no longer produces sufficient improvement.

The selected checkpoint is restored before final evaluation.

### L2 Regularization

L2 regularization adds a weight magnitude penalty to the training objective.

It does not introduce additional trainable parameters.

### Dropout

Dropout introduces stochastic masking of hidden activations during training.

It does not introduce additional trainable parameters.

Dropout is disabled during inference.

### Generalization Gap

The accuracy-based generalization gap is:

$$
G=A_{\text{training}}-A_{\text{validation}}
$$

A smaller gap does not necessarily indicate a superior model.

Absolute validation performance must also be considered.

### Relevant Implementations

- [optimizers.py](../src/optimizers.py)
- [gradient_clipping.py](../src/gradient_clipping.py)
- [training.py](../src/training.py)
- [regularization.py](../src/regularization.py)
- [regularized_training.py](../src/regularized_training.py)

---

## Checkpoint Documentation

### Checkpoint Formats

The project uses two principal checkpoint formats.

| Format | Principal Use |
|---|---|
| JSON | NumPy model parameters and training checkpoints |
| PT | PyTorch reference model checkpoint |

### JSON Model Checkpoints

JSON checkpoints provide a human-readable serialization format.

Depending on the research milestone, a checkpoint may contain:

- Architecture.
- Trainable weights.
- Biases.
- Activation configuration.
- Regularization configuration.
- Optimizer state.
- Training metadata.
- Dataset fingerprints.
- Split fingerprints.
- Random-number generator state.

### Conceptual Checkpoint Structure

The following structure illustrates the principal components of a complete checkpoint.

```json
{
  "model": {
    "architecture": [784, 128, 64, 10]
  },
  "optimizer": {},
  "metadata": {
    "epoch": 0,
    "dataset_sha256": "...",
    "split_sha256": "..."
  }
}
```

This is a conceptual illustration only.

It is not a complete loadable checkpoint and does not represent an actual trained model.

The exact serialization schema is defined by the corresponding source implementation.

### Model State Versus Optimizer State

Model state contains the information required to reconstruct the neural network and its learned parameters.

Optimizer state contains additional information required to reproduce or continue the optimization process.

For Adam, optimizer state may include:

- First-moment estimates.
- Second-moment estimates.
- Update counters.
- Learning rate.
- Beta coefficients.
- Numerical stabilization constants.

### Checkpoint Metadata

Metadata provides experimental context.

Relevant metadata may include:

- Research day.
- Architecture.
- Completed epoch.
- Validation loss.
- Validation accuracy.
- Optimizer configuration.
- Dataset identity.
- Dataset partition identity.
- Selected hyperparameters.
- Training history.

### Inference Restoration

Inference generally requires:

- Compatible model implementation.
- Model architecture.
- Trained parameters.
- Required model configuration.

Optimizer state is not normally required for inference.

### Training Restoration

Resuming training may additionally require:

- Optimizer state.
- Training epoch.
- Random-number generator state.
- Historical dataset partitions.
- Batch ordering information.
- Early stopping state.

Restoring only model parameters is not necessarily equivalent to restoring the complete training process.

### PyTorch Checkpoints

The Day 9 PyTorch checkpoint preserves the reference model state and associated research information.

The original Day 9 notebook provides the authoritative restoration procedure.

PyTorch checkpoint files should only be loaded from trusted sources.

Some serialization methods can execute arbitrary code during loading.

Use restricted weight-only loading where supported and compatible with the checkpoint format.

### Relevant Source Module

[checkpointing.py](../src/checkpointing.py)

---

## Model Restoration

### Restoration Requirements

Historical model restoration requires compatibility between:

- Checkpoint schema.
- Model architecture.
- Source implementation.
- Numerical representation.
- Optimizer configuration, when applicable.
- Dataset provenance, for historical evaluation.
- Historical split manifest.

The project preserves historical source modules to reduce compatibility problems.

### Install Application Dependencies

Run the following command in a terminal opened at the repository root:

```bash
python -m pip install -r requirements.txt
```

PyTorch is not required for the final NumPy application.

### Inspect Checkpoint Metadata

The following example inspects the final application checkpoint without constructing a model.

```python
import json
from pathlib import Path

checkpoint_path = Path(
    "models/day10_application_model.json"
)

if not checkpoint_path.is_file():

    raise FileNotFoundError(
        checkpoint_path
    )

checkpoint = json.loads(
    checkpoint_path.read_text(
        encoding="utf-8"
    )
)

print("Top-level checkpoint fields:")

for field in checkpoint:

    print(field)

print("\nCheckpoint metadata:")

metadata = checkpoint.get(
    "metadata",
    {}
)

for key, value in metadata.items():

    if isinstance(
        value,
        (str, int, float, bool)
    ):

        print(
            f"{key}: {value}"
        )
```

This procedure does not modify the checkpoint.

### Inspect Final Application Configuration

```python
import json
from pathlib import Path

config_path = Path(
    "application/application_config.json"
)

configuration = json.loads(
    config_path.read_text(
        encoding="utf-8"
    )
)

fields = [
    "selected_research_day",
    "model_type",
    "architecture",
    "parameter_count",
    "benchmark_test_accuracy",
    "benchmark_macro_f1",
    "model_sha256"
]

for field in fields:

    print(
        field,
        ":",
        configuration[field]
    )
```

The actual configuration determines the selected application architecture and benchmark results.

### Restore the Final Application Model

Execute the following Python code from the repository root.

```python
import sys
from pathlib import Path

ROOT = Path.cwd()

sys.path.insert(
    0,
    str(ROOT / "src")
)

from application_inference import (
    load_application_model
)

model_path = (
    ROOT /
    "models" /
    "day10_application_model.json"
)

config_path = (
    ROOT /
    "application" /
    "application_config.json"
)

model, configuration = (
    load_application_model(
        model_path,
        config_path
    )
)

print(
    "Selected research day:",
    configuration["selected_research_day"]
)

print(
    "Model architecture:",
    model.architecture
)

print(
    "Trainable parameters:",
    model.parameter_count()
)

print("Model restoration: SUCCESS")
```

The application restoration function verifies the checkpoint SHA-256 fingerprint before reconstructing the model.

It additionally verifies the restored architecture and parameter count against the application configuration.

### Historical Day 7 and Day 8 Restoration

The Day 10 notebook provides the complete historical restoration procedure.

The workflow uses the appropriate model class:

| Historical Model | Model Class |
|---|---|
| Day 7 | NeuralNetwork |
| Day 8 | RegularizedNetwork |

The restoration process recovers the corresponding optimizer configuration from the checkpoint metadata.

Historical evaluation also verifies dataset and split fingerprints.

Consult the original notebook before attempting to resume historical training.

[Day 10 Restoration Notebook](../notebooks/10_final_reproducibility_audit_and_application.ipynb)

### PyTorch Model Restoration

The Day 9 notebook contains the original PyTorch checkpoint restoration procedure.

Install PyTorch only when reproducing the independent reference experiments.

```bash
python -m pip install torch
```

Use a PyTorch version compatible with the recorded research environment.

The exact checkpoint fields and model constructor should be obtained from the Day 9 notebook and reference source module.

- [Day 9 Notebook](../notebooks/09_pytorch_comparison_and_error_analysis.ipynb)
- [PyTorch Reference Implementation](../src/pytorch_reference.py)

---

## Programmatic Inference

The final application model can perform inference independently of Streamlit.

### Example 1 — Inference Using a Prepared MNIST Image

```python
import sys
from pathlib import Path

import numpy as np

ROOT = Path.cwd()

sys.path.insert(
    0,
    str(ROOT / "src")
)

from application_inference import (
    load_application_model,
    classify_digit
)

model, configuration = (
    load_application_model(
        ROOT / "models" /
        "day10_application_model.json",

        ROOT / "application" /
        "application_config.json"
    )
)

with np.load(
    "mnist.npz",
    allow_pickle=False
) as dataset:

    image = dataset["x_test"][0]

    actual_digit = int(
        dataset["y_test"][0]
    )

result = classify_digit(
    model,
    image
)

print(
    "Actual digit:",
    actual_digit
)

print(
    "Predicted digit:",
    result["predicted_digit"]
)

print(
    "Confidence:",
    result["confidence"]
)

print(
    "Class probabilities:",
    result["probabilities"]
)
```

This example requires the original MNIST archive to be available in the repository root.

For historical benchmark reproduction, verify the dataset fingerprint before loading the images.

See the [dataset documentation](../data/README.md) for the complete dataset reconstruction procedure.

### Example 2 — Inference Using an Uploaded Image

```python
import sys
from pathlib import Path

ROOT = Path.cwd()

sys.path.insert(
    0,
    str(ROOT / "src")
)

from image_preprocessing import (
    load_uploaded_image,
    prepare_uploaded_digit
)

from application_inference import (
    load_application_model,
    classify_digit
)

model, configuration = (
    load_application_model(
        ROOT / "models" /
        "day10_application_model.json",

        ROOT / "application" /
        "application_config.json"
    )
)

image_path = Path("digit.png")

image_bytes = image_path.read_bytes()

original_image = load_uploaded_image(
    image_bytes
)

processed_image = prepare_uploaded_digit(
    original_image,
    polarity="auto"
)

result = classify_digit(
    model,
    processed_image
)

print(
    "Predicted digit:",
    result["predicted_digit"]
)

print(
    "Confidence:",
    f"{result['confidence']:.2%}"
)

for digit, probability in enumerate(
    result["probabilities"]
):

    print(
        f"Digit {digit}: {probability:.6f}"
    )
```

Replace digit.png with the path to an existing handwritten digit image.

### Example 3 — Visualize Prediction Probabilities

Install Matplotlib if it is not already available:

```bash
python -m pip install matplotlib
```

After executing the preceding inference example:

```python
import matplotlib.pyplot as plt

digits = list(range(10))

probabilities = result[
    "probabilities"
]

fig, ax = plt.subplots(
    figsize=(9, 5)
)

ax.bar(
    digits,
    probabilities
)

ax.set_xticks(digits)

ax.set_ylim(0, 1.05)

ax.set_xlabel(
    "Digit class"
)

ax.set_ylabel(
    "Predicted probability"
)

ax.set_title(
    "Handwritten Digit Prediction"
)

plt.show()
```

### Example 4 — Verify Probability Output

```python
import numpy as np

probabilities = np.asarray(
    result["probabilities"],
    dtype=np.float64
)

assert probabilities.shape == (10,)

assert np.isfinite(
    probabilities
).all()

assert np.all(
    probabilities >= 0
)

assert np.all(
    probabilities <= 1
)

assert np.isclose(
    probabilities.sum(),
    1.0
)

assert result["predicted_digit"] == int(
    probabilities.argmax()
)

print("Probability output: VERIFIED")
```

These checks verify the structure and numerical consistency of the output.

They do not establish that the predicted digit is correct.

### Run the Streamlit Application

From the repository root:

```bash
python -m streamlit run application/app.py
```

Open:

http://localhost:8501

[Complete Application Documentation](../application/README.md)

---

## Model Evaluation

### Classification Accuracy

$$
\text{Accuracy}
=
\frac{\text{Correct predictions}}
{\text{Total predictions}}
$$

Accuracy measures the proportion of correctly classified samples.

### Precision

$$
\text{Precision}
=
\frac{TP}{TP+FP}
$$

Precision measures the proportion of predicted positive samples that are correct.

### Recall

$$
\text{Recall}
=
\frac{TP}{TP+FN}
$$

Recall measures the proportion of actual positive samples that are correctly identified.

### F1 Score

$$
F_1=
2\frac{\text{Precision}\times\text{Recall}}
{\text{Precision}+\text{Recall}}
$$

### Macro F1

$$
F_{1,\text{macro}}
=
\frac{1}{K}
\sum_{k=1}^{K}F_{1,k}
$$

Macro F1 assigns equal importance to each class.

### Weighted F1

$$
F_{1,\text{weighted}}
=
\sum_{k=1}^{K}
\frac{n_k}{N}F_{1,k}
$$

Weighted F1 accounts for class support.

### Cross-Entropy

Cross-entropy evaluates the probability assigned to the correct target class.

A model may achieve high classification accuracy while producing relatively poor cross-entropy if its incorrect predictions are excessively confident.

### Confusion Matrix

A confusion matrix records actual and predicted class relationships.

For MNIST:

- Rows represent actual digit classes.
- Columns represent predicted digit classes.
- Diagonal values represent correct classifications.
- Off-diagonal values represent classification errors.

### Model Confidence

The predicted confidence is the largest output probability.

$$
C=\max_k p_k
$$

A high confidence value does not guarantee that the prediction is correct.

### Historical Model Comparison

| Model | Training Samples | Principal Evaluation Purpose |
|---|---:|---|
| Day 6 synthetic model | 600 | Nonlinear classification and training verification |
| Day 7 MNIST model | 55,000 | Full-dataset benchmark |
| Day 8 selected model | 55,000 | Hyperparameter and regularization investigation |
| Day 9 NumPy model | 10,000 | Controlled framework comparison |
| Day 9 PyTorch model | 10,000 | Independent reference comparison |
| Day 10 application model | No additional training | Historical restoration and standalone inference |

The Day 9 models use fewer training samples than the Day 7 and Day 8 models.

Historical accuracy differences cannot therefore be attributed exclusively to implementation quality.

### Authoritative Model Results

| Research Day | Evaluation Record |
|---|---|
| Day 7 | [Final Test Metrics](../experiments/mnist_handwritten_digit_classification/day07_final_test_metrics.csv) |
| Day 8 | [Final Test Metrics](../experiments/hyperparameter_tuning_and_regularization/day08_final_test_metrics.csv) |
| Day 9 | [Framework Test Metrics](../experiments/pytorch_comparison_and_error_analysis/day09_framework_test_metrics.csv) |
| Day 10 | [Final Test Metrics](../experiments/final_reproducibility_audit_and_application/day10_final_test_metrics.csv) |

### Final Model Results

The actual selected architecture, test accuracy, macro F1, weighted F1, test loss and measured inference latency are recorded in:

[day10_final_project_summary.json](../experiments/final_reproducibility_audit_and_application/day10_final_project_summary.json)

This machine-readable record provides the authoritative final model results.

No state-of-the-art performance claim is made.

---

## Model Integrity Verification

### SHA-256 Fingerprinting

SHA-256 fingerprints establish whether a file matches a recorded reference.

The project uses fingerprints to investigate:

- Model checkpoint identity.
- Historical source identity.
- Dataset identity.
- Experimental split identity.
- Research archive integrity.

### Verify the Final Model Checkpoint

Execute the following Python code from the repository root.

```python
import hashlib
import json
from pathlib import Path

model_path = Path(
    "models/day10_application_model.json"
)

config_path = Path(
    "application/application_config.json"
)

configuration = json.loads(
    config_path.read_text(
        encoding="utf-8"
    )
)

digest = hashlib.sha256()

with model_path.open("rb") as file:

    for block in iter(
        lambda: file.read(1024 * 1024),
        b""
    ):

        digest.update(block)

actual_hash = digest.hexdigest()

expected_hash = configuration[
    "model_sha256"
]

print(
    "Expected SHA-256:",
    expected_hash
)

print(
    "Actual SHA-256:",
    actual_hash
)

if actual_hash != expected_hash:

    raise ValueError(
        "Model checkpoint fingerprint mismatch."
    )

print("Model checkpoint identity: VERIFIED")
```

Do not modify the recorded fingerprint merely to bypass failed verification.

### Verify Historical Checkpoint Identity

The final application checkpoint is a verified copy of the selected Day 7 or Day 8 checkpoint.

The following example compares the final model against the selected historical source.

```python
import hashlib
import json
from pathlib import Path

configuration = json.loads(
    Path(
        "application/application_config.json"
    ).read_text(
        encoding="utf-8"
    )
)

selected_day = int(
    configuration[
        "selected_research_day"
    ]
)

historical_models = {
    7: Path(
        "models/day07_mnist_best_checkpoint.json"
    ),
    8: Path(
        "models/day08_selected_model_checkpoint.json"
    )
}

if selected_day not in historical_models:

    raise ValueError(
        "Unexpected historical model origin."
    )

historical_path = historical_models[
    selected_day
]

application_path = Path(
    "models/day10_application_model.json"
)


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


historical_hash = sha256_file(
    historical_path
)

application_hash = sha256_file(
    application_path
)

assert historical_hash == application_hash

assert application_hash == (
    configuration["model_sha256"]
)

print(
    "Selected historical day:",
    selected_day
)

print(
    "Historical checkpoint identity: VERIFIED"
)
```

### Verify Model Architecture and Parameter Count

```python
import json
from pathlib import Path

configuration = json.loads(
    Path(
        "application/application_config.json"
    ).read_text(
        encoding="utf-8"
    )
)

architecture = configuration[
    "architecture"
]

expected_parameters = configuration[
    "parameter_count"
]

calculated_parameters = sum(
    input_width * output_width + output_width

    for input_width, output_width in zip(
        architecture[:-1],
        architecture[1:]
    )
)

assert calculated_parameters == (
    expected_parameters
)

assert architecture[0] == 784

assert architecture[-1] == 10

print(
    "Architecture:",
    architecture
)

print(
    "Parameters:",
    calculated_parameters
)

print("Architecture accounting: PASS")
```

### Verify Model Files Against Historical Manifests

Historical model fingerprints are preserved in the corresponding research artifact manifests.

Relevant records include:

- [Day 7 Artifact Manifest](../experiments/mnist_handwritten_digit_classification/artifact_integrity_manifest.csv)
- [Day 8 Artifact Manifest](../experiments/hyperparameter_tuning_and_regularization/artifact_integrity_manifest.csv)
- [Day 9 Artifact Manifest](../experiments/pytorch_comparison_and_error_analysis/artifact_integrity_manifest.csv)
- [Day 10 Artifact Manifest](../experiments/final_reproducibility_audit_and_application/artifact_integrity_manifest.csv)

The original research archives provide the preferred source when exact historical file identity is required.

### Historical Verification Scope

A matching fingerprint establishes file identity relative to the recorded reference.

It does not independently establish:

- Scientific correctness.
- Model accuracy.
- Absence of implementation errors.
- Authenticity of an untrusted reference.
- Generalization to external datasets.
- Production-grade model reliability.

### Final Research Integrity

The Day 10 workflow includes:

| Component | Count |
|---|---:|
| Historical research days audited | 9 |
| Essential historical archives | 3 |
| Historical source modules | 17 |
| Total reusable source modules | 19 |
| Candidate models restored | 2 |
| Individual inference checks | 100 |
| Final automated integrity checks | 33 |
| Final artifact hashes | 69 |

Historical archive verification coverage is reported separately from successful application verification.

[Final Integrity Audit](../experiments/final_reproducibility_audit_and_application/day10_final_integrity_audit.csv)

[Final Completion Record](../experiments/final_reproducibility_audit_and_application/experiment_complete.json)

---

## Final Model Card

### Model Details

| Property | Description |
|---|---|
| Model name | NeuralNetwork-FromScratch Digit Classifier |
| Developer | Darma |
| Model family | Fully connected multilayer neural network |
| Implementation | NumPy |
| Training dataset | MNIST |
| Training samples | 55,000 |
| Validation samples | 5,000 |
| Official test samples | 10,000 |
| Input dimensions | 784 normalized features |
| Output classes | 10 |
| Supported digits | 0–9 |
| Model origin | Validation-selected Day 7 or Day 8 checkpoint |
| Checkpoint format | JSON |
| Inference device | CPU |
| Application interface | Streamlit |
| Model selection criterion | Validation cross-entropy |

### Model Architecture

The exact final architecture and parameter count are recorded in:

[application_config.json](../application/application_config.json)

### Intended Use

The final model is intended for:

- Educational artificial intelligence demonstrations.
- Neural network mathematics investigation.
- Machine learning implementation studies.
- Handwritten digit classification experiments.
- Reproducible model restoration.
- Independent AI research portfolios.
- Standalone inference demonstrations.

### Out-of-Scope Use

The model is not intended for:

- General optical character recognition.
- Handwritten sentence recognition.
- Multi-digit number recognition.
- Identity verification.
- Financial document processing.
- Medical decision-making.
- Safety-critical classification.
- Production-grade automated document analysis.
- Reliable detection of arbitrary non-digit images.

### Training Data

The model was trained using the historical MNIST training partition containing 55,000 images.

The validation partition contains 5,000 images.

The official test partition contains 10,000 images.

See:

[Dataset Documentation](../data/README.md)

### Input Requirements

| Property | Requirement |
|---|---|
| Supported upload formats | PNG and JPEG |
| Maximum upload size | 5 MiB |
| Maximum image size | 16 million pixels |
| Expected image content | One handwritten digit |
| Final image representation | 28 × 28 grayscale |
| Normalized feature range | 0–1 |

### Output Format

The application inference function returns:

- Predicted digit.
- Maximum predicted probability.
- Ten class probabilities.

The class probabilities approximately sum to one.

### Evaluation

The final model is evaluated using:

- Classification accuracy.
- Cross-entropy.
- Macro F1.
- Weighted F1.
- Per-class precision.
- Per-class recall.
- Per-class F1.
- Confusion matrix.

The measured results are recorded in the final experimental summary.

### Evaluation Evidence

[Final Project Summary](../experiments/final_reproducibility_audit_and_application/day10_final_project_summary.json)

[Final Test Metrics](../experiments/final_reproducibility_audit_and_application/day10_final_test_metrics.csv)

### Ethical Considerations

The model is intended for educational and research purposes.

The project does not attempt to identify individuals through handwriting.

Users should avoid uploading images containing unnecessary personal or confidential information.

The model should not be used as the sole basis for consequential decisions.

### Known Limitations

- Restricted to ten digit classes.
- Fully connected architecture.
- Limited input resolution.
- No dedicated non-digit rejection class.
- Sensitivity to unusual handwriting.
- Sensitivity to image preprocessing.
- Potentially overconfident incorrect predictions.
- Limited external handwriting evaluation.
- Repeated benchmark usage during research.

### Model Availability

[Final Application Checkpoint](day10_application_model.json)

### Model License

See the repository's [LICENSE](../LICENSE) file for applicable project licensing terms.

Third-party datasets and software remain subject to their respective licenses and usage conditions.

---

## Model Limitations

### Fully Connected Architecture

The principal MNIST models use fully connected neural networks.

They do not explicitly exploit spatial image structure through convolutional operations.

### Input Resolution

The model operates on 28 × 28 grayscale images.

Fine-grained image information may be lost during resizing and normalization.

### Limited Class Coverage

The model predicts one of ten digit classes.

It does not contain dedicated classes for letters, symbols, blank documents or arbitrary objects.

### Synthetic Classification Generalization

The early synthetic models provide controlled learning experiments.

Their results do not establish equivalent performance on naturally occurring datasets.

### Hyperparameter Search

Day 8 investigates twelve controlled configurations.

The search does not establish globally optimal architectures or hyperparameters.

### Reduced Tuning Dataset

Hyperparameter ranking uses a 10,000-image training subset.

The resulting rankings may differ under full-dataset training.

### Single Principal Random Seed

The principal training experiments use a fixed random seed.

The research does not establish comprehensive statistical robustness across independent initializations.

### Validation Reuse

Repeated use of validation data during hyperparameter and checkpoint selection may introduce validation-specific selection bias.

### Official Test Reuse

The official MNIST test partition is evaluated across multiple research milestones.

Consequently, it should not be interpreted as a completely untouched final benchmark for the entire research programme.

### Numerical Verification Scope

Agreement with finite-difference calculations and PyTorch supports numerical correctness under the tested conditions.

It does not establish correctness for every possible model architecture or input.

### Confidence Calibration

Softmax confidence is not necessarily a calibrated estimate of real-world correctness.

A model can produce high confidence for an incorrect prediction.

### External Handwriting

Uploaded handwriting may differ from MNIST in:

- Stroke thickness.
- Writing style.
- Orientation.
- Background complexity.
- Lighting.
- Contrast.
- Digit position.
- Camera quality.

MNIST benchmark accuracy does not guarantee equivalent real-world accuracy.

### Out-of-Distribution Inputs

The classifier may assign a digit class to an unrelated image.

The application rejects certain invalid inputs but does not implement comprehensive out-of-distribution detection.

### Checkpoint Compatibility

Historical checkpoint restoration depends on compatible source implementations and serialization schemas.

A checkpoint may not load correctly if its corresponding architecture or source implementation is modified.

### Computational Performance

Inference latency depends on:

- CPU hardware.
- Numerical libraries.
- Thread configuration.
- Runtime conditions.
- Batch size.
- Numerical precision.

The reported timing results do not establish universal performance rankings.

### Application Testing Coverage

Automated inference and Streamlit startup tests establish specific aspects of application functionality.

They do not establish complete browser interaction coverage or production deployment readiness.

---

## Future Model Research

Potential extensions include:

### Neural Network Architectures

- Convolutional neural networks from scratch.
- Deeper fully connected networks.
- Residual connections.
- Batch normalization.
- Alternative activation functions.
- Parameter-efficient architectures.

### Optimization

- Learning rate scheduling.
- Additional optimizer implementations.
- Decoupled weight decay.
- Equal-update-budget comparisons.
- Gradient noise investigation.
- Multi-seed optimization experiments.

### Regularization

- Expanded L2 coefficient searches.
- Additional dropout configurations.
- Data augmentation.
- Combined regularization strategies.
- Multi-seed generalization analysis.

### Numerical Precision

- Float32 training.
- Mixed-precision experiments.
- Reduced-precision inference.
- Quantization.
- Model compression.
- Memory efficiency investigations.

### Independent Verification

- Additional PyTorch architecture comparisons.
- Broader randomized gradient tests.
- Multi-seed framework comparisons.
- Automated regression testing.
- Continuous integration.
- GPU-based reference benchmarking.

### Classification Research

- Fashion-MNIST classification.
- Extended handwritten character recognition.
- Independent external handwriting evaluation.
- Multi-digit recognition.
- Out-of-distribution detection.
- Confidence calibration.
- Independent final holdout evaluation.

### Application Research

- Interactive digit drawing.
- Improved foreground segmentation.
- Center-of-mass image alignment.
- Real-world handwriting robustness.
- Model version management.
- Public application deployment.
- Expanded automated application testing.

These are proposed research directions rather than completed research milestones.

---

## Related Source Modules

The complete project contains nineteen reusable Python source modules.

The following modules are particularly relevant to model implementation and restoration.

| Module | Responsibility |
|---|---|
| [activations.py](../src/activations.py) | Neural network activation functions |
| [activation_backward.py](../src/activation_backward.py) | Activation derivatives |
| [initialization.py](../src/initialization.py) | Parameter initialization |
| [dense.py](../src/dense.py) | Fully connected neural network layers |
| [network.py](../src/network.py) | Principal NumPy neural network |
| [losses.py](../src/losses.py) | Loss functions and gradients |
| [gradient_check.py](../src/gradient_check.py) | Numerical gradient verification |
| [optimizers.py](../src/optimizers.py) | Gradient-based optimization |
| [gradient_clipping.py](../src/gradient_clipping.py) | Gradient norm control |
| [training.py](../src/training.py) | Training and early stopping |
| [checkpointing.py](../src/checkpointing.py) | Model and optimizer state preservation |
| [evaluation.py](../src/evaluation.py) | Classification evaluation |
| [mnist_inference.py](../src/mnist_inference.py) | MNIST-compatible inference |
| [regularization.py](../src/regularization.py) | L2 and inverted dropout |
| [regularized_network.py](../src/regularized_network.py) | Regularization-capable network |
| [regularized_training.py](../src/regularized_training.py) | Regularized training |
| [pytorch_reference.py](../src/pytorch_reference.py) | Independent PyTorch reference |
| [image_preprocessing.py](../src/image_preprocessing.py) | Uploaded-image preprocessing |
| [application_inference.py](../src/application_inference.py) | Verified model restoration and inference |

---

## Related Project Documentation

| Documentation | Description |
|---|---|
| [Main Project README](../README.md) | Complete research project overview |
| [Dataset Documentation](../data/README.md) | Dataset provenance and experimental partitions |
| [Experimental Documentation](../experiments/README.md) | Research methodology and numerical evidence |
| [Research Figures](../figures/README.md) | Research visualization documentation |
| [Source Directory](../src/) | Reusable model implementations |
| [Research Notebooks](../notebooks/) | Original experimental execution |
| [Application Documentation](../application/README.md) | Installation, configuration and inference |

---

## References

### Neural Network Foundations

Goodfellow, I., Bengio, Y., and Courville, A. (2016).

Deep Learning.

MIT Press.

https://www.deeplearningbook.org/

### Neural Networks and Deep Learning

Nielsen, M. A.

Neural Networks and Deep Learning.

http://neuralnetworksanddeeplearning.com/

### Backpropagation

Rumelhart, D. E., Hinton, G. E., and Williams, R. J. (1986).

Learning representations by back-propagating errors.

Nature, 323, 533–536.

https://doi.org/10.1038/323533a0

### Xavier Initialization

Glorot, X., and Bengio, Y. (2010).

Understanding the difficulty of training deep feedforward neural networks.

https://proceedings.mlr.press/v9/glorot10a.html

### He Initialization

He, K., Zhang, X., Ren, S., and Sun, J. (2015).

Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification.

https://arxiv.org/abs/1502.01852

### Adam Optimization

Kingma, D. P., and Ba, J. (2015).

Adam: A Method for Stochastic Optimization.

https://arxiv.org/abs/1412.6980

### Dropout

Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., and Salakhutdinov, R. (2014).

Dropout: A Simple Way to Prevent Neural Networks from Overfitting.

Journal of Machine Learning Research, 15, 1929–1958.

https://jmlr.org/papers/v15/srivastava14a.html

### MNIST

LeCun, Y., Bottou, L., Bengio, Y., and Haffner, P. (1998).

Gradient-Based Learning Applied to Document Recognition.

Proceedings of the IEEE, 86(11), 2278–2324.

https://doi.org/10.1109/5.726791

### Confidence Calibration

Guo, C., Pleiss, G., Sun, Y., and Weinberger, K. Q. (2017).

On Calibration of Modern Neural Networks.

https://proceedings.mlr.press/v70/guo17a.html

### Model Cards

Mitchell, M., et al. (2019).

Model Cards for Model Reporting.

https://arxiv.org/abs/1810.03993

### NumPy Documentation

https://numpy.org/doc/

### PyTorch Documentation

https://docs.pytorch.org/

### PyTorch Serialization Documentation

https://docs.pytorch.org/docs/stable/notes/serialization.html

### Streamlit Documentation

https://docs.streamlit.io/

### Python Hashlib Documentation

https://docs.python.org/3/library/hashlib.html

---

## Research Transparency

AI-assisted development and debugging were used during the research workflow.

The project preserves experimental execution records, model checkpoints, numerical verification results and research limitations to support transparent interpretation of its findings.

Model performance claims should be evaluated against the original experimental records.

The project does not claim state-of-the-art benchmark performance or universal mathematical correctness.

---

## Author

**Darma**

Independent AI learner and aspiring artificial intelligence researcher.

### Research Interests

- Artificial intelligence.
- Machine learning.
- Deep learning.
- Neural network mathematics.
- Numerical optimization.
- Computer vision.
- Natural language processing.
- Scientific computing.
- Reproducible artificial intelligence research.

### Research Portfolio

NeuralNetwork-FromScratch forms part of an independent artificial intelligence learning and research portfolio.

The project complements HausaBridge, a Hausa–English machine translation research project investigating low-resource natural language processing.

Together, the projects investigate mathematical foundations, machine learning implementation, experimental verification and practical artificial intelligence applications.

---

## License

See the repository's [LICENSE](../LICENSE) file for applicable project licensing terms.

Third-party datasets, software libraries and referenced research materials remain subject to their respective licenses and usage conditions.

---

## Model Research Status

**Completed — Days 1–10**

The model research programme includes:

- Artificial neuron implementation.
- Perceptron parameter preservation.
- Multilayer neural network construction.
- Activation function implementation.
- Loss function implementation.
- Numerical gradient verification.
- Manual backpropagation.
- Gradient-based optimization.
- Gradient clipping.
- End-to-end neural network training.
- Synthetic nonlinear classification.
- Early stopping.
- Persistent checkpointing.
- MNIST handwritten digit classification.
- Hyperparameter tuning.
- L2 regularization.
- Inverted dropout.
- Independent PyTorch verification.
- Numerical precision investigation.
- Historical model restoration.
- Validation-based application model selection.
- Model fingerprint verification.
- Standalone NumPy inference.
- Streamlit application integration.

The preserved model checkpoints and experimental records provide evidence supporting the completed research programme.

---

## Final Research Statement

NeuralNetwork-FromScratch demonstrates the progressive development of artificial neural networks from elementary mathematical operations to a trained handwritten digit recognition model.

The project emphasizes understanding the computational mechanisms responsible for learning rather than relying exclusively on high-level deep learning abstractions.

The preserved model checkpoints support historical reproducibility, independent numerical investigation and practical standalone inference.

The final application demonstrates how a neural network implemented using NumPy can be transformed into a functional artificial intelligence system supported by transparent experimental evidence.

---

**NeuralNetwork-FromScratch**

*From artificial neurons to verified neural networks and practical artificial intelligence.*

**Researcher: Darma**
