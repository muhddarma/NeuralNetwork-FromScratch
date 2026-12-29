
# Experimental Research Documentation

## NeuralNetwork-FromScratch — Days 1–10

![Research](https://img.shields.io/badge/Research-10%20Milestones-success)
![Implementation](https://img.shields.io/badge/Implementation-NumPy-blue)
![Verification](https://img.shields.io/badge/Verification-PyTorch-EE4C2C)
![Dataset](https://img.shields.io/badge/Benchmark-MNIST-orange)
![Integrity](https://img.shields.io/badge/Integrity-SHA256-blue)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

## Overview

This directory contains the experimental research evidence generated throughout the NeuralNetwork-FromScratch project.

The research investigates artificial neural networks from their mathematical foundations to practical implementation, training, optimization, evaluation, independent numerical verification and application development.

The primary neural network is implemented directly using Python and NumPy rather than relying on automatic differentiation or high-level deep learning abstractions.

PyTorch is introduced as an independent reference implementation during Day 9.

The experimental programme consists of ten progressive research milestones, each investigating specific mathematical, computational or machine learning questions.

The experimental artifacts preserve:

- Research configurations.
- Mathematical verification results.
- Numerical gradient comparisons.
- Optimization experiments.
- Training histories.
- Dataset provenance.
- Model evaluation metrics.
- Hyperparameter comparisons.
- Regularization experiments.
- Classification error analysis.
- Computational performance measurements.
- Model restoration verification.
- Application verification.
- Research findings.
- Research limitations.
- Environment inventories.
- SHA-256 artifact integrity manifests.

The objective is to preserve experimental evidence supporting the implemented neural network rather than relying exclusively on final accuracy measurements.

---

## Table of Contents

- [Research Objectives](#research-objectives)
- [Experimental Directory Structure](#experimental-directory-structure)
- [Research Roadmap](#research-roadmap)
- [Experimental Methodology](#experimental-methodology)
- [Day 1 — Mathematical Foundations](#day-1--mathematical-foundations)
- [Day 2 — Activation Functions and Forward Propagation](#day-2--activation-functions-and-forward-propagation)
- [Day 3 — Loss Functions and Gradient Checking](#day-3--loss-functions-and-gradient-checking)
- [Day 4 — Backpropagation](#day-4--backpropagation)
- [Day 5 — Optimization Algorithms](#day-5--optimization-algorithms)
- [Day 6 — Complete Trainable Neural Network](#day-6--complete-trainable-neural-network)
- [Day 7 — MNIST Classification](#day-7--mnist-classification)
- [Day 8 — Hyperparameter Tuning and Regularization](#day-8--hyperparameter-tuning-and-regularization)
- [Day 9 — PyTorch Comparison and Error Analysis](#day-9--pytorch-comparison-and-error-analysis)
- [Day 10 — Final Reproducibility Audit and Application](#day-10--final-reproducibility-audit-and-application)
- [Evaluation Metrics](#evaluation-metrics)
- [Cross-Experiment Comparison](#cross-experiment-comparison)
- [Research Findings](#research-findings)
- [Research Integrity](#research-integrity)
- [Reproducing the Experiments](#reproducing-the-experiments)
- [Research Limitations](#research-limitations)
- [Future Experimental Research](#future-experimental-research)
- [References](#references)
- [Author](#author)

---

## Research Objectives

The experimental research programme investigates the following objectives:

1. Establish the mathematical foundations of artificial neural networks.
2. Implement artificial neurons directly using NumPy.
3. Investigate nonlinear activation functions.
4. Verify multilayer forward propagation.
5. Implement numerically stable loss functions.
6. Verify analytical gradients using numerical differentiation.
7. Implement manual backpropagation.
8. Investigate gradient-based optimization algorithms.
9. Construct a reusable trainable neural network.
10. Investigate nonlinear synthetic classification.
11. Implement early stopping and persistent checkpointing.
12. Apply the neural network to MNIST classification.
13. Investigate hyperparameter sensitivity.
14. Implement L2 regularization and inverted dropout.
15. Compare independently implemented operations against PyTorch.
16. Investigate classification errors and numerical precision.
17. Benchmark computational performance.
18. Verify historical experimental reproducibility.
19. Restore trained models for standalone inference.
20. Develop and verify a handwritten digit recognition application.

---

## Experimental Directory Structure

    experiments/
    |
    |-- mathematical_foundations/
    |
    |-- activation_functions_and_forward_propagation/
    |
    |-- loss_functions_and_gradient_checking/
    |
    |-- backpropagation_from_first_principles/
    |
    |-- gradient_descent_and_optimization/
    |
    |-- complete_trainable_neural_network/
    |
    |-- mnist_handwritten_digit_classification/
    |
    |-- hyperparameter_tuning_and_regularization/
    |
    |-- pytorch_comparison_and_error_analysis/
    |
    |-- final_reproducibility_audit_and_application/
    |
    `-- README.md

Each experimental directory contains the corresponding research outputs.

Reusable source implementations are preserved separately in the src directory.

Research visualizations are preserved in the figures directory.

Trained model checkpoints are preserved in the models directory.

Dataset provenance and split manifests are preserved in the data directory.

---

## Research Roadmap

| Day | Research Milestone | Principal Experimental Focus | Status |
|---|---|---|---|
| 1 | Mathematical Foundations | Artificial neurons and perceptron computations | Completed |
| 2 | Activation Functions and Forward Propagation | Nonlinear transformations and dense layers | Completed |
| 3 | Loss Functions and Gradient Checking | Objective functions and numerical derivatives | Completed |
| 4 | Backpropagation | Manual gradient propagation | Completed |
| 5 | Optimization Algorithms | Parameter updates and convergence | Completed |
| 6 | Complete Trainable Neural Network | Synthetic nonlinear classification | Completed |
| 7 | MNIST Classification | Full-dataset handwritten digit recognition | Completed |
| 8 | Hyperparameter Tuning and Regularization | Controlled configuration comparisons | Completed |
| 9 | PyTorch Comparison and Error Analysis | Independent numerical verification | Completed |
| 10 | Final Reproducibility Audit and Application | Historical recovery and standalone inference | Completed |

---

## Experimental Methodology

### Research Design

The project follows a progressive experimental methodology.

Each milestone introduces new mathematical or computational capabilities while preserving previously developed implementations.

The general research workflow is:

    Research question
           |
           v
    Mathematical formulation
           |
           v
    NumPy implementation
           |
           v
    Controlled experiment
           |
           v
    Numerical verification
           |
           v
    Experimental evaluation
           |
           v
    Research interpretation
           |
           v
    Artifact preservation
           |
           v
    Reproducibility verification

### Primary Implementation

The principal neural network implementation uses NumPy for:

- Matrix multiplication.
- Parameter initialization.
- Activation functions.
- Forward propagation.
- Loss computation.
- Analytical gradient calculation.
- Manual backpropagation.
- Gradient clipping.
- Optimizer updates.
- Regularization.
- Training.
- Evaluation.
- Inference.

Automatic differentiation is not used for the principal NumPy implementation.

### Independent Reference Implementation

PyTorch is introduced during Day 9 to independently investigate numerical correctness.

The reference implementation supports comparisons of:

- Initial model parameters.
- Forward propagation.
- Softmax probabilities.
- Cross-entropy losses.
- Analytical gradients.
- Regularization gradients.
- Adam updates.
- Gradient clipping.
- Controlled training trajectories.
- Classification predictions.

### Experimental Controls

Depending on the research milestone, controlled experimental conditions include:

- Fixed random seeds.
- Identical datasets.
- Preserved split indices.
- Identical initial parameters.
- Controlled batch ordering.
- Consistent learning rates.
- Consistent numerical precision.
- Equivalent network architectures.
- Consistent evaluation metrics.

Intentional differences between experimental configurations are documented.

### Numerical Precision

Float64 precision is used in the principal MNIST and independent numerical comparison experiments.

Day 9 additionally investigates Float32 inference and its differences relative to Float64 inference.

### Research Environment

The original research workflow uses:

| Component | Purpose |
|---|---|
| Python | Programming language |
| NumPy | Neural network implementation |
| Pandas | Experimental data management |
| Matplotlib | Research visualization |
| Pillow | Image processing |
| PyTorch | Independent reference verification |
| Streamlit | Final application interface |
| Google Colab | Notebook execution |
| Google Drive | Persistent experimental storage |
| GitHub | Research publication |

Execution-specific package versions are preserved in the corresponding environment inventory artifacts.

### Experimental Reporting

Measured results are generated through notebook execution.

The project preserves actual numerical outputs rather than requiring experiments to produce predetermined accuracy improvements.

Negative results, unsuccessful configurations and observed limitations remain scientifically relevant.

---

## Day 1 — Mathematical Foundations

### Research Title

Mathematical Foundations and Artificial Neurons

### Research Question

How can the fundamental computations of an artificial neuron be represented using elementary mathematics and NumPy?

### Research Objectives

- Investigate scalar operations.
- Investigate vector operations.
- Investigate matrix operations.
- Understand dot products.
- Implement weighted sums.
- Investigate bias terms.
- Implement artificial neuron computations.
- Investigate elementary perceptron behaviour.

### Mathematical Formulation

An artificial neuron computes a weighted combination of its inputs.

$$
z=\sum_{i=1}^{n}w_ix_i+b
$$

The neuron output is obtained by applying an activation function.

$$
a=f(z)
$$

Where:

- x represents input features.
- w represents trainable weights.
- b represents the bias.
- z represents the weighted input.
- a represents the neuron output.

### Experimental Methodology

Small numerical examples are used to investigate the relationship between input features, weights, biases and neuron outputs.

The experiments emphasize mathematical understanding and verification against elementary calculations.

### Principal Investigations

| Investigation | Purpose |
|---|---|
| Scalar arithmetic | Establish numerical foundations |
| Vector operations | Represent feature collections |
| Matrix operations | Prepare for multilayer computations |
| Dot products | Calculate weighted inputs |
| Bias investigation | Understand decision boundary shifts |
| Artificial neuron | Implement elementary neural computation |
| Perceptron behaviour | Investigate basic classification |

### Research Significance

Day 1 establishes the mathematical foundations required for subsequent neural network implementation.

The experiments are not intended to establish large-scale predictive performance.

### Research Evidence

The experimental directory contains the generated mathematical examples, numerical outputs and corresponding verification records.

[Day 1 Experimental Artifacts](mathematical_foundations/)

[Day 1 Research Notebook](../notebooks/01_mathematical_foundations_and_artificial_neurons.ipynb)

---

## Day 2 — Activation Functions and Forward Propagation

### Research Title

Activation Functions and Forward Propagation

### Research Question

How do nonlinear activation functions and multilayer transformations allow neural networks to represent complex relationships?

### Research Objectives

- Implement activation functions.
- Investigate activation derivatives.
- Examine numerical stability.
- Implement parameter initialization.
- Implement dense layers.
- Construct multilayer forward propagation.
- Investigate intermediate activation values.
- Verify parameter dimensions.

### Mathematical Formulation

A dense layer computes:

$$
Z=XW+b
$$

The activation output is:

$$
A=f(Z)
$$

### ReLU

$$
f(z)=\max(0,z)
$$

### Sigmoid

$$
f(z)=\frac{1}{1+e^{-z}}
$$

### Hyperbolic Tangent

$$
f(z)=\tanh(z)
$$

### Softmax

$$
p_i=\frac{e^{z_i}}{\sum_{j=1}^{K}e^{z_j}}
$$

Numerically stable softmax subtracts the maximum logit before exponentiation.

### Experimental Methodology

Controlled numerical inputs are passed through activation functions and dense neural network layers.

The experiments investigate:

- Activation ranges.
- Nonlinear behaviour.
- Saturation.
- Derivative behaviour.
- Weight initialization.
- Input and output dimensions.
- Intermediate layer representations.

### Research Significance

Nonlinear activation functions allow multilayer neural networks to represent relationships beyond linear transformations.

Day 2 introduces reusable components required for later training experiments.

### Relevant Source Modules

- activations.py
- initialization.py
- dense.py
- network.py

### Research Evidence

[Day 2 Experimental Artifacts](activation_functions_and_forward_propagation/)

[Day 2 Research Notebook](../notebooks/02_activation_functions_and_forward_propagation.ipynb)

---

## Day 3 — Loss Functions and Gradient Checking

### Research Title

Loss Functions and Numerical Gradient Checking

### Research Question

How can neural network prediction errors be quantified, and how can analytical derivatives be independently verified?

### Research Objectives

- Implement loss functions.
- Investigate numerical stability.
- Derive analytical loss gradients.
- Implement finite-difference gradient approximation.
- Compare analytical and numerical gradients.
- Investigate numerical error.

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

The numerical approximation is compared against the analytical gradient.

### Absolute Gradient Error

$$
E_{\text{absolute}}
=
|g_{\text{analytical}}-g_{\text{numerical}}|
$$

### Relative Gradient Error

One possible relative error measure is:

$$
E_{\text{relative}}
=
\frac{|g_{\text{analytical}}-g_{\text{numerical}}|}
{|g_{\text{analytical}}|+|g_{\text{numerical}}|+\epsilon}
$$

The execution-specific verification criteria are documented in the research artifacts.

### Experimental Methodology

Controlled predictions and target values are used to evaluate loss functions.

Individual parameters are perturbed to approximate numerical derivatives.

The resulting gradients are compared using documented tolerances.

### Research Significance

Gradient checking provides an independent numerical method for investigating the correctness of analytical derivatives.

It establishes a verification foundation for manual backpropagation.

### Relevant Source Modules

- losses.py
- gradient_check.py

### Research Evidence

[Day 3 Experimental Artifacts](loss_functions_and_gradient_checking/)

[Day 3 Research Notebook](../notebooks/03_loss_functions_and_numerical_gradient_checking.ipynb)

---

## Day 4 — Backpropagation

### Research Title

Backpropagation from First Principles

### Research Question

How can gradients be propagated backward through multiple neural network layers without automatic differentiation?

### Research Objectives

- Implement the chain rule.
- Implement activation derivatives.
- Calculate weight gradients.
- Calculate bias gradients.
- Propagate gradients between layers.
- Implement complete manual backpropagation.
- Verify analytical gradients numerically.

### Mathematical Formulation

For layer l:

$$
Z^{[l]}=A^{[l-1]}W^{[l]}+b^{[l]}
$$

$$
A^{[l]}=f(Z^{[l]})
$$

The backward computation includes:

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

Batch averaging is incorporated consistently according to the implemented loss-gradient convention.

### Experimental Methodology

Controlled multilayer neural networks are constructed using known inputs and targets.

Forward propagation produces predictions and intermediate activations.

Backward propagation computes analytical gradients for the trainable parameters.

Numerical gradient checking is used to investigate gradient correctness.

### Principal Investigations

- Layer-wise gradient dimensions.
- Activation derivative behaviour.
- Weight-gradient propagation.
- Bias-gradient propagation.
- Chain rule consistency.
- Numerical gradient agreement.
- Gradient magnitude behaviour.

### Research Significance

Day 4 establishes the central learning mechanism of the neural network.

The primary implementation computes gradients explicitly rather than relying on automatic differentiation.

### Relevant Source Modules

- activation_backward.py
- dense.py
- network.py
- gradient_check.py

### Research Evidence

[Day 4 Experimental Artifacts](backpropagation_from_first_principles/)

[Day 4 Research Notebook](../notebooks/04_backpropagation_from_first_principles.ipynb)

---

## Day 5 — Optimization Algorithms

### Research Title

Gradient Descent and Optimization Algorithms

### Research Question

How do different gradient-based optimization algorithms affect parameter updates and neural network convergence?

### Research Objectives

- Implement gradient-based optimizers.
- Investigate learning rate sensitivity.
- Implement momentum-based updates.
- Investigate adaptive optimization.
- Implement Adam.
- Implement gradient clipping.
- Verify optimizer equations.
- Compare training convergence.
- Preserve trained experimental models.
- Verify model restoration.

### Gradient Descent

$$
\theta_{t+1}
=
\theta_t-\eta g_t
$$

Where:

- θ represents trainable parameters.
- η represents the learning rate.
- g represents the calculated gradient.

### Momentum

A common momentum formulation is:

$$
v_t=\beta v_{t-1}+g_t
$$

$$
\theta_{t+1}=\theta_t-\eta v_t
$$

Equivalent momentum formulations may incorporate different scaling conventions.

The exact implementation is preserved in optimizers.py.

### Adam

Adam maintains first-moment and second-moment estimates.

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t
$$

$$
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2
$$

Bias correction is applied:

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

When the gradient norm exceeds the configured maximum:

$$
g_{\text{clipped}}
=
g\frac{c}{\|g\|_2}
$$

Where c represents the clipping threshold.

### Experimental Methodology

Optimization algorithms are investigated using controlled classification problems.

The experiments examine:

- Initial parameter conditions.
- Learning rates.
- Sequential optimizer updates.
- Training losses.
- Convergence behaviour.
- Gradient magnitudes.
- Clipping behaviour.
- Trained model restoration.

Optimizer equations are additionally investigated using manually calculated reference updates.

### Experimental Outputs

| Component | Reported Count |
|---|---:|
| Recovered and exported source modules | 9 |
| Trained experimental models | 6 |
| Passed integrity checks | 29 |
| Verified artifact hashes | 56 |

### Research Evidence

[Optimizer Equation Verification](gradient_descent_and_optimization/optimizer_equation_verification.csv)

[Day 5 Experimental Artifacts](gradient_descent_and_optimization/)

[Day 5 Research Notebook](../notebooks/05_gradient_descent_and_optimization_algorithms.ipynb)

### Relevant Source Modules

- optimizers.py
- gradient_clipping.py

### Research Significance

Day 5 transforms the neural network from a system capable of calculating gradients into a system capable of updating its trainable parameters.

Optimization comparisons are interpreted according to the measured experimental conditions rather than assuming that one optimizer is universally superior.

---

## Day 6 — Complete Trainable Neural Network

### Research Title

Complete Trainable Multilayer Neural Network

### Research Question

Can the independently implemented neural network learn nonlinear classification boundaries using a complete reusable training pipeline?

### Research Objectives

- Integrate historical source modules.
- Construct a complete trainable network.
- Generate a synthetic nonlinear classification dataset.
- Establish independent experimental partitions.
- Implement mini-batch training.
- Implement early stopping.
- Implement persistent checkpointing.
- Restore the best model.
- Verify training reproducibility.
- Evaluate classification performance.
- Verify standalone source execution.

### Experimental Dataset

The Day 6 experiments use a synthetic XOR-style nonlinear classification dataset.

| Partition | Samples |
|---|---:|
| Training | 600 |
| Validation | 150 |
| Test | 150 |
| Total | 900 |

The dataset is preserved in:

[synthetic_xor_day06.csv](../data/synthetic_xor_day06.csv)

### Experimental Methodology

The neural network is trained using the designated training partition.

Validation performance is monitored during training.

The early stopping mechanism investigates whether continued training produces sufficient validation improvement.

Persistent checkpoints preserve the model and optimizer state.

The selected checkpoint is restored before final test evaluation.

### Training Pipeline

    Initialize neural network
               |
               v
    Select mini-batch
               |
               v
    Forward propagation
               |
               v
    Calculate training loss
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
    Checkpoint and early stopping
               |
               v
    Restore selected model
               |
               v
    Test evaluation

### Early Stopping

Early stopping monitors validation performance.

Training may terminate when validation loss fails to improve sufficiently over the configured patience interval.

The selected checkpoint corresponds to the recorded validation improvement criterion.

### Checkpointing

Checkpoint files preserve information required for model restoration, including model parameters and optimizer state.

The checkpoint restoration experiments investigate whether the restored model reproduces the expected predictions.

### Principal Verification Targets

| Verification | Scope |
|---|---|
| Historical archive recovery | Day 5 |
| Historical source recovery | 9 modules |
| Training dataset | 600 samples |
| Validation dataset | 150 samples |
| Test dataset | 150 samples |
| Early stopping | Unit verification |
| Checkpointing | Unit verification |
| Training reproducibility | Controlled repeated execution |
| Standalone execution | Fresh Python process |
| Reusable source modules | 11 |
| Research figures | 5 |
| Final integrity audit | 23 checks |

### Relevant Source Modules

- training.py
- checkpointing.py

### Research Evidence

[Day 6 Final Integrity Audit](complete_trainable_neural_network/day06_final_integrity_audit.csv)

[Day 6 Experimental Artifacts](complete_trainable_neural_network/)

[Day 6 Research Notebook](../notebooks/06_complete_trainable_multilayer_neural_network.ipynb)

### Research Significance

Day 6 establishes the reusable end-to-end training infrastructure required for subsequent MNIST classification.

Synthetic nonlinear classification provides a controlled test of learning behaviour but does not establish equivalent real-world performance.

---

## Day 7 — MNIST Classification

### Research Title

MNIST Handwritten Digit Classification

### Research Question

Can a fully connected neural network implemented directly using NumPy learn to classify handwritten digits from the MNIST benchmark?

### Research Objectives

- Acquire and verify MNIST.
- Establish reproducible dataset partitions.
- Investigate class distributions.
- Normalize grayscale image features.
- Investigate exact image overlap.
- Train a multiclass neural network.
- Apply Adam optimization.
- Monitor validation performance.
- Preserve epoch checkpoints.
- Restore the selected model.
- Evaluate the official MNIST test partition.
- Investigate classification errors.
- Implement individual digit inference.

### Dataset Configuration

| Dataset Property | Value |
|---|---|
| Dataset | MNIST |
| Official training samples | 60,000 |
| Experimental training samples | 55,000 |
| Validation samples | 5,000 |
| Official test samples | 10,000 |
| Image dimensions | 28 × 28 |
| Input features | 784 |
| Output classes | 10 |
| Pixel normalization | Division by 255 |
| Principal numerical precision | Float64 |

### Neural Network Architecture

    784 → 128 → 64 → 10

The network uses fully connected layers with nonlinear hidden activations and multiclass output probabilities.

### Parameter Accounting

| Layer | Parameters |
|---|---:|
| Input to hidden layer 1 | 100,480 |
| Hidden layer 1 to hidden layer 2 | 8,256 |
| Hidden layer 2 to output | 650 |
| Total | 109,386 |

### Experimental Methodology

The original MNIST training partition is divided into independent training and validation subsets.

The official test partition remains separate from gradient-based training.

Training is performed using the custom NumPy implementation.

Validation loss is monitored for checkpoint selection and early stopping.

The selected checkpoint is restored before official test evaluation.

### Evaluation Metrics

The research investigates:

- Training loss.
- Validation loss.
- Training accuracy.
- Validation accuracy.
- Official test accuracy.
- Test cross-entropy.
- Precision.
- Recall.
- F1 score.
- Macro-averaged classification metrics.
- Weighted F1.
- Confusion matrices.
- Prediction confidence.
- Classification errors.

### Research Visualizations

#### MNIST Samples

![MNIST Samples](../figures/day07_mnist_sample_images.png)

#### Training Convergence

![Training and Validation Loss](../figures/day07_training_validation_loss.png)

#### Classification Performance

![MNIST Confusion Matrix](../figures/day07_test_confusion_matrix.png)

### Reported Research Outputs

| Component | Count |
|---|---:|
| Experimental training images | 55,000 |
| Validation images | 5,000 |
| Official test images | 10,000 |
| Trainable parameters | 109,386 |
| Reusable source modules | 13 |
| Passed integrity checks | 41 |
| Verified artifact hashes | 63 |

### Principal Research Artifacts

| Artifact | Purpose |
|---|---|
| [Final Test Metrics](mnist_handwritten_digit_classification/day07_final_test_metrics.csv) | Official benchmark results |
| [Dataset Provenance](../data/mnist/day07_dataset_provenance.json) | Original dataset identity |
| [Split Manifest](../data/mnist/day07_mnist_split_manifest.csv) | Historical partition assignments |
| [Model Checkpoint](../models/day07_mnist_best_checkpoint.json) | Selected trained model |

### Relevant Source Modules

- evaluation.py
- mnist_inference.py

### Research Significance

Day 7 establishes the principal full-dataset MNIST benchmark for the independently implemented NumPy neural network.

The experiment demonstrates the practical integration of mathematical foundations, forward propagation, manual backpropagation, optimization and model evaluation.

[Day 7 Experimental Artifacts](mnist_handwritten_digit_classification/)

[Day 7 Research Notebook](../notebooks/07_mnist_handwritten_digit_classification.ipynb)

---

## Day 8 — Hyperparameter Tuning and Regularization

### Research Title

Hyperparameter Tuning and Regularization

### Research Question

How do learning rate, batch size, network architecture, L2 regularization and dropout influence neural network performance and generalization?

### Research Objectives

- Recover the verified Day 7 dataset.
- Preserve historical experimental partitions.
- Construct a balanced tuning subset.
- Investigate learning rate sensitivity.
- Compare mini-batch sizes.
- Investigate network width and depth.
- Implement L2 regularization.
- Implement inverted dropout.
- Verify regularization gradients.
- Investigate generalization gaps.
- Select hyperparameters using validation loss.
- Train the selected configuration on the full training partition.
- Compare historical benchmark results.

### Experimental Configuration

| Property | Value |
|---|---|
| Dataset | MNIST |
| Tuning training samples | 10,000 |
| Samples per digit | 1,000 |
| Validation samples | 5,000 |
| Full training samples | 55,000 |
| Official test samples | 10,000 |
| Hyperparameter configurations | 12 |
| Tuning epochs per configuration | 5 |
| Total tuning epoch records | 60 |
| Final maximum training epochs | 15 |
| Early stopping patience | 4 |
| Optimizer | Adam |
| Random seed | 42 |
| Numerical precision | Float64 |
| Selection criterion | Minimum validation loss |

### Baseline Configuration

| Hyperparameter | Value |
|---|---|
| Architecture | 784–128–64–10 |
| Learning rate | 0.001 |
| Batch size | 128 |
| Dropout rate | 0.0 |
| L2 coefficient | 0.0 |

### Controlled Hyperparameter Experiments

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

Most trials modify one principal factor relative to the baseline.

The combined regularization trial modifies both dropout and L2.

This is a limited controlled search rather than an exhaustive factorial experiment.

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

The regularized weight gradient is:

$$
\nabla_WL_{\text{total}}
=
\nabla_WL_{\text{data}}+\lambda W
$$

Bias parameters are excluded from the implemented L2 penalty.

### L2 Verification

The research investigates:

- Correct penalty calculation.
- Correct analytical gradient.
- Numerical gradient agreement.
- Zero-regularization behaviour.

### Inverted Dropout

During training:

$$
\tilde{a}
=
\frac{m\odot a}{1-p}
$$

Where:

- p represents the dropout probability.
- m represents a Bernoulli mask.
- The scaling preserves the expected activation magnitude.

Dropout is disabled during validation and inference.

### Dropout Verification

The experiments investigate:

- Observed dropout proportions.
- Expected activation preservation.
- Deterministic inference.
- Backward mask consistency.
- Stochastic training behaviour.
- Checkpoint preservation of random-number generator state.

### Generalization Gap

The accuracy-based generalization gap is calculated as:

$$
G=A_{\text{training}}-A_{\text{validation}}
$$

A smaller positive gap can indicate reduced overfitting.

However, a smaller gap alone does not establish superior predictive performance.

Both validation loss and validation accuracy must be considered.

### Hyperparameter Selection

The twelve configurations are ranked using their minimum recorded validation loss.

The official test partition is not used for hyperparameter ranking.

The selected configuration is initialized and trained using the full 55,000-image training partition.

The selected full-training checkpoint is subsequently restored for test evaluation.

### Research Visualizations

#### Hyperparameter Ranking

![Hyperparameter Ranking](../figures/day08_hyperparameter_ranking.png)

#### Learning Rate Sensitivity

![Learning Rate Sensitivity](../figures/day08_learning_rate_sensitivity.png)

#### Batch Size Sensitivity

![Batch Size Sensitivity](../figures/day08_batch_size_sensitivity.png)

#### Architecture Comparison

![Architecture Comparison](../figures/day08_architecture_comparison.png)

#### Regularization Comparison

![Regularization Comparison](../figures/day08_regularization_comparison.png)

#### Generalization Gap

![Generalization Gap](../figures/day08_generalization_gap.png)

#### Final Training Convergence

![Final Training Loss](../figures/day08_final_training_loss.png)

### Principal Experimental Artifacts

| Artifact | Purpose |
|---|---|
| [Experiment Configuration](hyperparameter_tuning_and_regularization/day08_experiment_configuration.json) | Principal research settings |
| [Tuning Subset](hyperparameter_tuning_and_regularization/day08_tuning_subset_manifest.csv) | Controlled training indices |
| [L2 Unit Tests](hyperparameter_tuning_and_regularization/day08_l2_unit_tests.csv) | L2 equation verification |
| [Dropout Unit Tests](hyperparameter_tuning_and_regularization/day08_dropout_unit_tests.csv) | Dropout mathematical verification |
| [Gradient Verification](hyperparameter_tuning_and_regularization/day08_regularized_gradient_verification.csv) | Numerical gradient comparison |
| [Checkpoint Tests](hyperparameter_tuning_and_regularization/day08_regularized_checkpoint_tests.csv) | Model and RNG restoration |
| [Hyperparameter Configurations](hyperparameter_tuning_and_regularization/day08_hyperparameter_configurations.csv) | Twelve experimental conditions |
| [Training History](hyperparameter_tuning_and_regularization/day08_hyperparameter_training_history.csv) | Sixty tuning epoch records |
| [Hyperparameter Results](hyperparameter_tuning_and_regularization/day08_hyperparameter_results.csv) | Experimental outcomes |
| [Hyperparameter Ranking](hyperparameter_tuning_and_regularization/day08_hyperparameter_ranking.csv) | Validation-based ranking |
| [Selected Configuration](hyperparameter_tuning_and_regularization/day08_selected_hyperparameters.json) | Selected hyperparameters |
| [Regularization Comparison](hyperparameter_tuning_and_regularization/day08_regularization_comparison.csv) | Generalization investigation |
| [Final Training History](hyperparameter_tuning_and_regularization/day08_final_training_history.csv) | Full-dataset training |
| [Final Test Metrics](hyperparameter_tuning_and_regularization/day08_final_test_metrics.csv) | Official benchmark |
| [Historical Comparison](hyperparameter_tuning_and_regularization/day08_day07_benchmark_comparison.csv) | Day 7 and Day 8 results |
| [Research Findings](hyperparameter_tuning_and_regularization/day08_research_findings.csv) | Supported research findings |
| [Research Limitations](hyperparameter_tuning_and_regularization/day08_research_limitations.csv) | Experimental limitations |
| [Integrity Audit](hyperparameter_tuning_and_regularization/day08_final_integrity_audit.csv) | Automated verification |
| [Experiment Summary](hyperparameter_tuning_and_regularization/day08_experiment_summary.csv) | Consolidated results |

### Research Output Inventory

| Component | Notebook Inventory |
|---|---:|
| Hyperparameter trials | 12 |
| Tuning epoch records | 60 |
| Research CSV files | 32 |
| Research figures | 12 |
| Reusable source modules | 16 |
| Other research artifacts | 6 |
| Integrity checks | 39 |
| Artifact hashes | 66 |
| Complete archive files | 67 |

The executed artifact manifest remains the authoritative record of the exported inventory.

### Relevant Source Modules

- regularization.py
- regularized_network.py
- regularized_training.py

### Research Significance

Day 8 establishes a controlled methodology for investigating hyperparameters and regularization.

The research does not assume that stronger regularization necessarily improves accuracy.

Observed improvements or reductions in performance are interpreted according to the measured experimental results.

[Day 8 Experimental Artifacts](hyperparameter_tuning_and_regularization/)

[Day 8 Research Notebook](../notebooks/08_hyperparameter_tuning_and_regularization.ipynb)

---

## Day 9 — PyTorch Comparison and Error Analysis

### Research Title

Independent PyTorch Comparison and Error Analysis

### Research Question

Do the independently implemented NumPy neural network computations agree with an established deep learning framework under equivalent experimental conditions?

### Research Objectives

- Recover verified historical source modules.
- Preserve the original MNIST dataset.
- Recover the exact Day 8 tuning subset.
- Construct an equivalent PyTorch network.
- Transfer identical initial parameters.
- Compare forward propagation.
- Compare categorical cross-entropy.
- Verify manual gradients against autograd.
- Verify L2 regularization.
- Verify fixed-mask dropout.
- Compare Adam updates.
- Compare gradient clipping.
- Conduct controlled paired training.
- Investigate classification agreement.
- Investigate numerical precision.
- Benchmark computational performance.
- Verify model restoration.

### Experimental Configuration

| Property | NumPy | PyTorch |
|---|---|---|
| Architecture | 784–128–64–10 | 784–128–64–10 |
| Trainable parameters | 109,386 | 109,386 |
| Initial parameters | Identical | Identical |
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
| Dropout | Disabled | Disabled |
| L2 during paired training | Disabled | Disabled |
| Numerical precision | Float64 | Float64 |
| CPU threads | 2 | 2 |

### Parameter Transfer

NumPy and PyTorch store dense-layer weight matrices using different orientations.

The parameter transfer applies:

$$
W_{\text{PyTorch}}=W_{\text{NumPy}}^T
$$

Bias vectors are reshaped as required.

The initial parameter identity experiment verifies that transferred values match exactly.

### Forward Propagation Verification

The reference experiment compares:

- Output logits.
- Softmax probabilities.

The principal numerical tolerances are:

| Tolerance | Value |
|---|---:|
| Absolute tolerance | 1e-9 |
| Relative tolerance | 1e-7 |

The numerical comparison follows an element-wise criterion of the form:

$$
|a-b|\leq \text{atol}+\text{rtol}|b|
$$

### Cross-Entropy Verification

The NumPy categorical cross-entropy implementation is compared against PyTorch cross-entropy.

Both implementations use the same inputs and target classes.

### Backpropagation Verification

The NumPy implementation calculates gradients manually.

The PyTorch reference calculates gradients using automatic differentiation.

The resulting weight and bias gradients are compared after correcting parameter orientation.

### Randomized Gradient Experiments

The research includes twenty controlled randomized input and target trials.

Each trial compares four parameter-gradient arrays.

| Property | Value |
|---|---:|
| Randomized trials | 20 |
| Parameter arrays per trial | 4 |
| Total gradient comparisons | 80 |

These trials investigate numerical agreement across different generated inputs and targets.

They do not constitute a comprehensive test of every possible network architecture or parameter initialization.

### L2 Regularization Verification

The NumPy regularized objective and analytical gradients are compared against an equivalent PyTorch objective.

The reference experiment uses an L2 coefficient of 0.001.

### Fixed-Mask Dropout Verification

NumPy and PyTorch use different random-number generators.

To isolate the mathematical dropout operation, the same dropout mask is applied to both implementations.

The experiment compares:

- Forward dropout output.
- Backward dropout gradient.

The dropout rate used in this experiment is 0.3.

This verifies the mathematical operation rather than identical random mask generation.

### Adam Verification

The custom Adam implementation is compared against PyTorch Adam using identical initial parameter values and sequential gradient inputs.

Twenty parameter update comparisons are performed.

### Gradient Clipping Verification

The custom global norm clipping implementation is compared against PyTorch gradient clipping.

The experiment investigates gradient scales of:

- 0.01
- 0.1
- 1.0
- 10.0
- 100.0

A separately documented numerical tolerance accommodates differences in numerical stabilization.

### Controlled Paired Training

Both networks are initialized with identical trainable parameters.

The same 10,000-image training subset and deterministic batch ordering are used.

The number of optimizer updates per epoch is:

$$
\left\lceil\frac{10000}{128}\right\rceil=79
$$

The total number of updates per implementation is:

$$
79\times5=395
$$

Training trajectories are compared using:

- Training loss.
- Validation loss.
- Training accuracy.
- Validation accuracy.
- Final parameter differences.

The experiment does not require identical final trained parameters because small numerical differences may accumulate over repeated updates.

### Classification Agreement

Prediction agreement is calculated as:

$$
A_{\text{agreement}}
=
\frac{1}{N}
\sum_{i=1}^{N}
\mathbb{1}
[\hat{y}_{i,\text{NumPy}}=\hat{y}_{i,\text{PyTorch}}]
$$

The agreement analysis distinguishes between:

- Identical predictions.
- Different predictions.
- Probability differences.
- Shared classification errors.
- Framework-specific classification errors.

### Error Overlap Analysis

| Category | Interpretation |
|---|---|
| Both correct | Both implementations classify the image correctly |
| NumPy only correct | NumPy is correct and PyTorch is incorrect |
| PyTorch only correct | PyTorch is correct and NumPy is incorrect |
| Both incorrect | Both implementations misclassify the image |

The four categories account for all 10,000 official test samples.

Zero prediction disagreements are a valid experimental result.

### Numerical Precision Analysis

Day 9 compares Float32 and Float64 inference using equivalent trained PyTorch parameters.

The experiment investigates:

- Parameter memory requirements.
- Maximum probability differences.
- Mean probability differences.
- Prediction agreement.

Float32 uses four bytes per parameter.

Float64 uses eight bytes per parameter.

The precision experiment investigates inference rather than Float32 training stability.

### Computational Performance Benchmark

The inference benchmark uses:

| Property | Value |
|---|---|
| Batch size | 512 images |
| Warm-up iterations | 5 per implementation |
| Recorded repetitions | 30 per implementation |
| Total timing records | 60 |
| Device | CPU |
| Timing method | perf_counter |
| Numerical precision | Float64 |

The benchmark alternates implementation execution order to reduce systematic ordering effects.

Measured latency excludes model loading and disk access.

Training timing includes the respective implementation's training-loop overhead.

The results are specific to the recorded execution environment.

### Research Visualizations

#### Forward Propagation Agreement

![Forward Comparison](../figures/day09_forward_comparison.png)

#### Manual Backpropagation versus Autograd

![Gradient Comparison](../figures/day09_gradient_comparison.png)

#### Adam Parameter Updates

![Adam Comparison](../figures/day09_adam_update_comparison.png)

#### Training Loss Comparison

![Training Loss](../figures/day09_training_loss_comparison.png)

#### Validation Accuracy Comparison

![Validation Accuracy](../figures/day09_validation_accuracy_comparison.png)

#### Training Trajectory Differences

![Trajectory Differences](../figures/day09_training_trajectory_difference.png)

#### Classification Error Overlap

![Error Overlap](../figures/day09_error_overlap.png)

#### Inference Latency

![Inference Latency](../figures/day09_inference_latency_comparison.png)

### Principal Experimental Artifacts

| Artifact | Purpose |
|---|---|
| [Initial Parameter Identity](pytorch_comparison_and_error_analysis/day09_initial_parameter_identity.csv) | Identical starting parameters |
| [Forward Comparison](pytorch_comparison_and_error_analysis/day09_forward_propagation_comparison.csv) | Logit and probability agreement |
| [Cross-Entropy Comparison](pytorch_comparison_and_error_analysis/day09_cross_entropy_comparison.csv) | Loss agreement |
| [Gradient Comparison](pytorch_comparison_and_error_analysis/day09_gradient_comparison.csv) | Manual gradients versus autograd |
| [Randomized Gradient Tests](pytorch_comparison_and_error_analysis/day09_randomized_gradient_tests.csv) | Eighty gradient comparisons |
| [L2 Comparison](pytorch_comparison_and_error_analysis/day09_l2_pytorch_comparison.csv) | Regularized objective and gradients |
| [Dropout Comparison](pytorch_comparison_and_error_analysis/day09_dropout_pytorch_comparison.csv) | Fixed-mask verification |
| [Adam Comparison](pytorch_comparison_and_error_analysis/day09_adam_update_comparison.csv) | Twenty optimizer update comparisons |
| [Gradient Clipping](pytorch_comparison_and_error_analysis/day09_gradient_clipping_comparison.csv) | Independent clipping verification |
| [Paired Training History](pytorch_comparison_and_error_analysis/day09_paired_training_history.csv) | Controlled training results |
| [Training Trajectory](pytorch_comparison_and_error_analysis/day09_training_trajectory_comparison.csv) | Numerical trajectory differences |
| [Trained Parameters](pytorch_comparison_and_error_analysis/day09_trained_parameter_comparison.csv) | Final parameter comparison |
| [Framework Test Metrics](pytorch_comparison_and_error_analysis/day09_framework_test_metrics.csv) | Official benchmark comparison |
| [Prediction Agreement](pytorch_comparison_and_error_analysis/day09_prediction_agreement.csv) | Classification agreement |
| [Test Predictions](pytorch_comparison_and_error_analysis/day09_test_predictions.csv) | Individual sample predictions |
| [Error Overlap](pytorch_comparison_and_error_analysis/day09_error_overlap_analysis.csv) | Shared and different errors |
| [Prediction Disagreements](pytorch_comparison_and_error_analysis/day09_prediction_disagreements.csv) | Differing classifications |
| [Shared Errors](pytorch_comparison_and_error_analysis/day09_shared_classification_errors.csv) | Common misclassifications |
| [Confused Digit Pairs](pytorch_comparison_and_error_analysis/day09_confused_digit_pairs.csv) | Classification error patterns |
| [Inference Timing Trials](pytorch_comparison_and_error_analysis/day09_inference_timing_trials.csv) | Raw timing measurements |
| [Performance Summary](pytorch_comparison_and_error_analysis/day09_computational_performance_summary.csv) | Computational performance |
| [Precision Analysis](pytorch_comparison_and_error_analysis/day09_numerical_precision_analysis.csv) | Float32 and Float64 comparison |
| [Model Restoration](pytorch_comparison_and_error_analysis/day09_model_restoration_verification.csv) | Checkpoint verification |
| [Research Findings](pytorch_comparison_and_error_analysis/day09_research_findings.csv) | Supported findings |
| [Research Limitations](pytorch_comparison_and_error_analysis/day09_research_limitations.csv) | Experimental limitations |
| [Integrity Audit](pytorch_comparison_and_error_analysis/day09_final_integrity_audit.csv) | Automated verification |
| [Experiment Summary](pytorch_comparison_and_error_analysis/day09_experiment_summary.csv) | Consolidated results |

### Reported Research Outputs

| Component | Count |
|---|---:|
| Randomized gradient comparisons | 80 |
| Adam update comparisons | 20 |
| Training epochs per implementation | 5 |
| Optimizer updates per implementation | 395 |
| Paired training history records | 10 |
| Official test samples | 10,000 |
| Inference timing records | 60 |
| Reusable source modules | 17 |
| Research CSV files | 39 |
| Research figures | 12 |
| Integrity checks | 42 |
| Verified artifact hashes | 73 |
| Complete archive files | 74 |

### Relevant Source Module

[pytorch_reference.py](../src/pytorch_reference.py)

### Preserved Model Checkpoints

- [NumPy Comparison Checkpoint](../models/day09_numpy_comparison_checkpoint.json)
- [PyTorch Comparison Checkpoint](../models/day09_pytorch_comparison_checkpoint.pt)

### Research Significance

Day 9 provides independent experimental evidence supporting the numerical correctness of the tested NumPy neural network operations.

Agreement with PyTorch strengthens confidence in the implementation but does not constitute a formal proof of correctness for every possible input.

[Day 9 Experimental Artifacts](pytorch_comparison_and_error_analysis/)

[Day 9 Research Notebook](../notebooks/09_pytorch_comparison_and_error_analysis.ipynb)

---

## Day 10 — Final Reproducibility Audit and Application

### Research Title

Final Reproducibility Audit and Handwritten Digit Recognition Application

### Research Question

Can the historical experimental results be verified, the trained models restored and the selected neural network used in a standalone handwritten digit recognition application?

### Research Objectives

- Audit historical research archives.
- Verify historical artifact fingerprints.
- Recover seventeen historical source modules.
- Preserve the original MNIST dataset.
- Restore historical experimental partitions.
- Restore Day 7 and Day 8 trained models.
- Compare candidate validation performance.
- Select the final application model.
- Reproduce historical test metrics.
- Implement uploaded-image preprocessing.
- Implement standalone inference.
- Verify application input handling.
- Verify model checkpoint fingerprints.
- Test Streamlit application startup.
- Benchmark individual inference.
- Package final research evidence.

### Historical Archive Audit

The historical audit investigates research archives from Days 1–9.

The verification workflow distinguishes between different levels of historical evidence.

| Status | Interpretation |
|---|---|
| Verified | Historical manifest artifact hashes matched |
| Legacy readable | Archive readable without a historical manifest |
| Partial verification | Some archive members lack manifest coverage |
| Missing | No corresponding archive was discovered |
| Failed | Archive or fingerprint verification failed |

The essential Day 7, Day 8 and Day 9 archives are required for final model restoration and source recovery.

Earlier historical evidence gaps, where present, are documented rather than concealed.

### Historical Source Recovery

Seventeen historical Python modules are recovered from the verified Day 9 archive.

Their SHA-256 fingerprints are compared against the historical artifact manifest.

Two new application modules are introduced during Day 10:

- image_preprocessing.py
- application_inference.py

The complete project contains nineteen reusable source modules.

### Application Model Candidates

| Candidate | Research Origin | Training Samples |
|---|---|---:|
| Original MNIST neural network | Day 7 | 55,000 |
| Validation-selected regularization-capable network | Day 8 | 55,000 |

The final application checkpoint is selected using validation cross-entropy.

The official test accuracy is not used directly for candidate ranking.

### Model Selection Procedure

    Restore Day 7 checkpoint
               |
               v
    Evaluate historical validation partition
               |
               |
    Restore Day 8 checkpoint
               |
               v
    Evaluate historical validation partition
               |
               v
    Compare validation cross-entropy
               |
               v
    Select lowest-loss candidate
               |
               v
    Preserve selected checkpoint
               |
               v
    Verify historical test metrics
               |
               v
    Application inference

The selected research day and final architecture are recorded in the generated application configuration and project summary.

### Historical Metric Reproduction

Both candidate models are restored and evaluated using the original official MNIST test partition.

The reproduction experiment compares:

- Historical test accuracy.
- Reproduced test accuracy.
- Historical test cross-entropy.
- Reproduced test cross-entropy.
- Historical macro F1.
- Reproduced macro F1.

The comparison uses documented numerical tolerances.

### Final Application

The application performs single-digit classification using a trained NumPy neural network.

Streamlit provides the interactive interface.

The application accepts PNG and JPEG image uploads.

### Application Input Configuration

| Property | Requirement |
|---|---|
| Supported formats | PNG and JPEG |
| Maximum upload size | 5 MiB |
| Maximum image size | 16 million pixels |
| Expected content | One handwritten digit |
| Supported classes | 0–9 |
| Final image dimensions | 28 × 28 |
| Input features | 784 |
| Inference implementation | NumPy |

### Image Preprocessing Experiments

The preprocessing workflow investigates:

- Image decoding.
- EXIF orientation correction.
- Grayscale conversion.
- Background polarity detection.
- Foreground cropping.
- Proportional resizing.
- Digit centering.
- Pixel normalization.

### Image Preprocessing Verification

Five preprocessing checks investigate:

1. Output dimensions.
2. Output pixel type.
3. Foreground preservation.
4. Background polarity consistency.
5. Original MNIST image preservation.

### Invalid Input Verification

Ten invalid input tests investigate rejection of:

1. Empty uploads.
2. Invalid image bytes.
3. Oversized uploads.
4. Blank white images.
5. Blank black images.
6. Invalid image object types.
7. Incorrect MNIST dimensions.
8. Invalid pixel ranges.
9. Nonfinite pixel values.
10. Invalid background polarity settings.

### Individual Inference Verification

One hundred individual MNIST samples are selected for inference consistency testing.

The sample collection includes ten examples from each digit class.

Individual application predictions are compared with the previously evaluated batch predictions.

This experiment verifies inference consistency rather than requiring every prediction to be correct.

### Transformed-Image Inference

Ten MNIST samples are transformed into enlarged images with inverted background polarity.

These transformed images are passed through the application upload preprocessing workflow.

The experiment investigates whether valid application outputs are produced.

It does not constitute an independent real-world handwriting benchmark.

### Standalone Execution Verification

The exported application inference engine is executed in a fresh Python process.

This verifies that inference can operate independently of the original notebook's in-memory state.

### Streamlit Application Verification

The application startup is investigated using Streamlit's application testing interface.

The automated smoke test verifies:

- Successful application execution.
- Absence of startup exceptions.
- Absence of rendered startup errors.
- Expected application title.

This is a startup verification experiment rather than complete browser interaction coverage.

### Checkpoint Fingerprint Verification

The application verifies the selected model checkpoint against the SHA-256 fingerprint stored in its configuration.

A separate experiment supplies an incorrect recorded fingerprint.

The expected behaviour is rejection of the mismatched checkpoint configuration.

### Application Inference Benchmark

| Property | Value |
|---|---|
| Warm-up iterations | 5 |
| Recorded repetitions | 30 |
| Input | Single MNIST image |
| Execution device | CPU |
| Timing method | perf_counter |

The measured latency includes the individual inference function's processing overhead.

It does not include complete browser interaction, image upload transfer or application startup.

### Research Visualizations

#### Historical Artifact Verification

![Historical Artifact Verification](../figures/day10_historical_artifact_verification.png)

#### Historical Archive Status

![Historical Archive Status](../figures/day10_historical_archive_status.png)

#### Application Model Selection

![Model Selection](../figures/day10_model_selection_comparison.png)

#### Historical Metric Reproduction

![Metric Reproduction](../figures/day10_historical_metric_reproduction.png)

#### Final Confusion Matrix

![Final Confusion Matrix](../figures/day10_final_confusion_matrix.png)

#### Final Per-Class Performance

![Per-Class Performance](../figures/day10_final_per_class_performance.png)

#### Individual Digit Predictions

![Application Predictions](../figures/day10_application_digit_predictions.png)

#### Application Preprocessing

![Application Preprocessing](../figures/day10_application_preprocessing_pipeline.png)

#### Application Inference Latency

![Application Latency](../figures/day10_application_inference_latency.png)

#### Probability Distribution

![Application Probabilities](../figures/day10_application_probability_distribution.png)

### Principal Experimental Artifacts

| Artifact | Purpose |
|---|---|
| [Archive Discovery](final_reproducibility_audit_and_application/day10_historical_archive_discovery.csv) | Historical archive availability |
| [Historical Archive Audit](final_reproducibility_audit_and_application/day10_historical_archive_audit.csv) | Historical verification status |
| [Historical Artifact Inventory](final_reproducibility_audit_and_application/day10_historical_artifact_inventory.csv) | Observed and verified fingerprints |
| [Essential Archive Verification](final_reproducibility_audit_and_application/day10_essential_archive_verification.csv) | Days 7–9 verification |
| [Historical Source Recovery](final_reproducibility_audit_and_application/day10_historical_source_recovery.csv) | Seventeen historical modules |
| [Dataset Verification](final_reproducibility_audit_and_application/day10_dataset_verification.csv) | Historical partition verification |
| [Candidate Validation Comparison](final_reproducibility_audit_and_application/day10_candidate_validation_comparison.csv) | Application model ranking |
| [Model Selection](final_reproducibility_audit_and_application/day10_application_model_selection.json) | Selected model configuration |
| [Historical Metric Reproduction](final_reproducibility_audit_and_application/day10_historical_metric_reproduction.csv) | Restored benchmark results |
| [Final Test Metrics](final_reproducibility_audit_and_application/day10_final_test_metrics.csv) | Final benchmark |
| [Per-Class Metrics](final_reproducibility_audit_and_application/day10_per_class_metrics.csv) | Digit-specific performance |
| [Final Test Predictions](final_reproducibility_audit_and_application/day10_final_test_predictions.csv) | Individual predictions |
| [Confusion Matrix](final_reproducibility_audit_and_application/day10_final_confusion_matrix.csv) | Classification accounting |
| [Preprocessing Tests](final_reproducibility_audit_and_application/day10_image_preprocessing_tests.csv) | Image transformation verification |
| [Invalid Input Tests](final_reproducibility_audit_and_application/day10_invalid_application_input_tests.csv) | Input rejection |
| [Model Restoration](final_reproducibility_audit_and_application/day10_application_model_restoration.csv) | Checkpoint restoration |
| [Individual Inference Tests](final_reproducibility_audit_and_application/day10_individual_inference_verification.csv) | One hundred consistency checks |
| [Uploaded Image Tests](final_reproducibility_audit_and_application/day10_uploaded_image_inference_tests.csv) | Transformed-image inference |
| [Source Inventory](final_reproducibility_audit_and_application/day10_final_source_inventory.csv) | Nineteen reusable modules |
| [Standalone Inference](final_reproducibility_audit_and_application/day10_standalone_inference_test.csv) | Independent Python execution |
| [Streamlit Startup Test](final_reproducibility_audit_and_application/day10_streamlit_application_test.csv) | Application smoke test |
| [Fingerprint Rejection](final_reproducibility_audit_and_application/day10_model_fingerprint_rejection_test.csv) | Checkpoint integrity protection |
| [Inference Latency](final_reproducibility_audit_and_application/day10_application_inference_latency.csv) | Thirty timing measurements |
| [Research Milestones](final_reproducibility_audit_and_application/day10_project_research_milestones.csv) | Complete research roadmap |
| [Research Findings](final_reproducibility_audit_and_application/day10_final_research_findings.csv) | Supported final findings |
| [Research Limitations](final_reproducibility_audit_and_application/day10_final_research_limitations.csv) | Final research limitations |
| [Environment Inventory](final_reproducibility_audit_and_application/day10_environment_inventory.csv) | Execution environment |
| [Final Integrity Audit](final_reproducibility_audit_and_application/day10_final_integrity_audit.csv) | Final automated verification |
| [Experiment Summary](final_reproducibility_audit_and_application/day10_experiment_summary.csv) | Consolidated experimental results |
| [Final Project Summary](final_reproducibility_audit_and_application/day10_final_project_summary.json) | Machine-readable final summary |
| [Research Conclusion](final_reproducibility_audit_and_application/notebook_conclusion.md) | Final research interpretation |
| [Artifact Manifest](final_reproducibility_audit_and_application/artifact_integrity_manifest.csv) | SHA-256 fingerprints |
| [Completion Record](final_reproducibility_audit_and_application/experiment_complete.json) | Final archive verification |

### Final Research Output Inventory

| Component | Count |
|---|---:|
| Historical research days audited | 9 |
| Essential historical archives | 3 |
| Historical source modules | 17 |
| Total reusable source modules | 19 |
| Candidate models restored | 2 |
| Image preprocessing checks | 5 |
| Invalid input checks | 10 |
| Individual inference consistency checks | 100 |
| Transformed-image inference tests | 10 |
| Inference timing trials | 30 |
| Research findings | 15 |
| Documented research limitations | 15 |
| Final integrity checks | 33 |
| Research CSV files | 29 |
| Research figures | 10 |
| Research artifact hashes | 69 |
| Complete research archive files | 70 |

Historical archive verification coverage is reported separately from the final application integrity checks.

### Final Application Assets

- [Application Model](../models/day10_application_model.json)
- [Application Configuration](../application/application_config.json)
- [Image Preprocessing Module](../src/image_preprocessing.py)
- [Application Inference Module](../src/application_inference.py)
- [Streamlit Application](../application/app.py)
- [Application Documentation](../application/README.md)

### Research Significance

Day 10 consolidates the complete research programme into a reusable application and historical reproducibility workflow.

The final milestone demonstrates that trained neural network parameters can be restored and used for practical inference without requiring PyTorch.

[Day 10 Experimental Artifacts](final_reproducibility_audit_and_application/)

[Day 10 Research Notebook](../notebooks/10_final_reproducibility_audit_and_application.ipynb)

---

## Evaluation Metrics

### Classification Accuracy

Classification accuracy measures the proportion of correctly classified samples.

$$
\text{Accuracy}
=
\frac{\text{Correct predictions}}
{\text{Total predictions}}
$$

### Precision

Precision measures the proportion of predicted positive samples that are correct.

$$
\text{Precision}
=
\frac{TP}{TP+FP}
$$

### Recall

Recall measures the proportion of actual positive samples that are correctly identified.

$$
\text{Recall}
=
\frac{TP}{TP+FN}
$$

### F1 Score

The F1 score is the harmonic mean of precision and recall.

$$
F_1=
2\frac{\text{Precision}\times\text{Recall}}
{\text{Precision}+\text{Recall}}
$$

### Macro F1

Macro F1 assigns equal importance to each class.

$$
F_{1,\text{macro}}
=
\frac{1}{K}
\sum_{k=1}^{K}F_{1,k}
$$

### Weighted F1

Weighted F1 accounts for class support.

$$
F_{1,\text{weighted}}
=
\sum_{k=1}^{K}
\frac{n_k}{N}F_{1,k}
$$

### Confusion Matrix

The confusion matrix records relationships between actual and predicted classes.

For MNIST, the confusion matrix contains ten rows and ten columns.

Rows represent actual digit classes.

Columns represent predicted digit classes.

The diagonal represents correctly classified samples.

Off-diagonal values represent classification errors.

### Cross-Entropy

Cross-entropy evaluates the probability assigned to the correct target class.

A model may achieve high classification accuracy while still producing relatively poor cross-entropy if its probability estimates are excessively confident on incorrect predictions.

### Generalization Gap

The accuracy-based generalization gap compares training accuracy with validation accuracy.

$$
G=A_{\text{training}}-A_{\text{validation}}
$$

The gap must be interpreted alongside absolute training and validation performance.

### Prediction Agreement

Prediction agreement measures the proportion of samples for which two implementations produce the same predicted class.

Agreement does not necessarily imply that the shared prediction is correct.

### Numerical Error

Numerical comparisons investigate absolute and relative differences between independently calculated values.

These measurements are particularly important for gradient verification and optimizer comparisons.

### Inference Latency

Inference latency measures the elapsed time required to perform a specified inference operation.

Timing measurements depend on hardware, software configuration, batch size and numerical precision.

### Throughput

Throughput measures the number of samples processed per unit time.

$$
\text{Throughput}
=
\frac{\text{Processed samples}}
{\text{Elapsed seconds}}
$$

### Confidence

Model confidence is the largest predicted class probability.

$$
C=\max_k p_k
$$

A high confidence value does not guarantee that the predicted class is correct.

---

## Cross-Experiment Comparison

### Historical Training Configuration

| Research Day | Dataset | Training Samples | Principal Objective |
|---|---|---:|---|
| Day 1 | Mathematical examples | Not applicable | Artificial neuron foundations |
| Day 2 | Controlled numerical inputs | Not applicable | Forward propagation |
| Day 3 | Synthetic numerical examples | Not applicable | Loss and gradient verification |
| Day 4 | Controlled neural network inputs | Not applicable | Backpropagation |
| Day 5 | Synthetic classification data | See experiment records | Optimizer comparison |
| Day 6 | Synthetic nonlinear dataset | 600 | Complete training pipeline |
| Day 7 | MNIST | 55,000 | Full-dataset classification |
| Day 8 tuning | MNIST | 10,000 | Hyperparameter selection |
| Day 8 final | MNIST | 55,000 | Selected configuration training |
| Day 9 NumPy | MNIST | 10,000 | Independent framework comparison |
| Day 9 PyTorch | MNIST | 10,000 | Reference framework comparison |
| Day 10 | Restored MNIST | No additional training | Reproduction and application |

### Historical Source Development

| Research Milestone | Principal Development |
|---|---|
| Days 1–4 | Mathematical and neural network foundations |
| Day 5 | Optimization and gradient clipping |
| Day 6 | Training and checkpointing |
| Day 7 | Evaluation and MNIST inference |
| Day 8 | Regularization-capable neural network |
| Day 9 | Independent PyTorch reference |
| Day 10 | Application preprocessing and inference |

### Source Module Growth

| Research Day | Reusable Source Modules |
|---|---:|
| Day 5 | 9 |
| Day 6 | 11 |
| Day 7 | 13 |
| Day 8 | 16 |
| Day 9 | 17 |
| Day 10 | 19 |

### Historical Benchmark Comparison

The principal MNIST benchmark comparisons are preserved in:

- [Day 7 Final Test Metrics](mnist_handwritten_digit_classification/day07_final_test_metrics.csv)
- [Day 8 Final Test Metrics](hyperparameter_tuning_and_regularization/day08_final_test_metrics.csv)
- [Day 7 and Day 8 Comparison](hyperparameter_tuning_and_regularization/day08_day07_benchmark_comparison.csv)
- [Day 9 Framework Test Metrics](pytorch_comparison_and_error_analysis/day09_framework_test_metrics.csv)
- [Day 9 Historical Comparison](pytorch_comparison_and_error_analysis/day09_historical_benchmark_comparison.csv)
- [Day 10 Final Test Metrics](final_reproducibility_audit_and_application/day10_final_test_metrics.csv)

### Historical Benchmark Visualization

![Historical Benchmark Comparison](../figures/day09_historical_benchmark_comparison.png)

### Interpretation

Day 7 and Day 8 final training use the full 55,000-image training partition.

Day 9 uses a reduced 10,000-image subset for controlled framework comparison.

Consequently, historical accuracy differences should not be attributed exclusively to implementation quality.

The most directly controlled framework comparison is between the two Day 9 implementations.

Day 10 restores previously trained models rather than introducing a newly trained benchmark model.

### Final Benchmark Results

The measured final accuracy, cross-entropy, macro F1, weighted F1, selected architecture and inference latency are recorded in:

[day10_final_project_summary.json](final_reproducibility_audit_and_application/day10_final_project_summary.json)

This machine-readable summary is the authoritative reference for the final application model results.

---

## Research Findings

The completed research programme provides experimental evidence supporting the following findings within the tested conditions.

### Mathematical Foundations

Artificial neuron computations can be implemented using weighted sums, biases and activation functions.

Dense neural network layers can be represented through matrix operations.

### Forward Propagation

Multilayer forward propagation can be implemented directly using NumPy.

Nonlinear activation functions allow the network to represent relationships beyond linear transformations.

### Numerical Gradient Verification

Finite-difference approximations provide an independent numerical method for investigating analytical gradient correctness.

### Manual Backpropagation

The chain rule can be implemented explicitly to calculate neural network parameter gradients.

### Optimization

Gradient-based optimization algorithms can update trainable neural network parameters without relying on high-level deep learning frameworks.

### Complete Training Pipeline

The implemented components can be integrated into a reusable training system supporting validation monitoring, early stopping and checkpoint restoration.

### MNIST Classification

The NumPy neural network can be trained and evaluated on the MNIST handwritten digit benchmark.

### Hyperparameter Investigation

Learning rate, batch size, architecture and regularization can be investigated using controlled experimental comparisons.

The measured results determine which configuration performs best under the specified validation criterion.

### Regularization

L2 regularization and inverted dropout can be implemented directly using NumPy.

Their mathematical behaviour can be investigated using numerical verification and independent reference computations.

### Independent Verification

The tested NumPy forward computations, analytical gradients and optimizer updates agree with the corresponding PyTorch reference operations within documented tolerances.

### Historical Reproducibility

Previously trained models can be restored and evaluated using preserved dataset partitions and recorded checkpoints.

### Practical Application

A trained NumPy neural network can be integrated into a standalone handwritten digit recognition application.

### Scope of Findings

The findings apply to the tested implementations, datasets, configurations and experimental conditions.

They do not establish:

- Universal mathematical correctness.
- Globally optimal hyperparameters.
- State-of-the-art classification performance.
- Universal optimizer superiority.
- Guaranteed real-world handwriting accuracy.
- Production-grade application reliability.

---

## Research Integrity

Research integrity is a central component of the experimental programme.

### Artifact Preservation

The research preserves structured evidence including:

| Artifact Type | Purpose |
|---|---|
| CSV | Numerical results and structured verification records |
| JSON | Configurations, model states and research summaries |
| PNG | Experimental visualizations |
| PY | Reusable source implementations |
| PT | PyTorch model and optimizer checkpoint |
| MD | Research conclusions and documentation |
| TXT | Application dependency requirements |
| TOML | Application runtime configuration |
| ZIP | Complete research and application archives |

### Artifact Integrity Manifests

Later research milestones generate SHA-256 artifact manifests.

The manifests record information such as:

- Filename.
- Artifact type.
- File size.
- Readability status.
- Structure verification status.
- SHA-256 fingerprint.

The complete research archive includes the artifact manifest in addition to the files covered by that manifest.

### SHA-256 Verification

SHA-256 fingerprints establish whether a file matches its recorded reference.

For example:

```python
import hashlib
from pathlib import Path

path = Path("artifact.csv")

digest = hashlib.sha256(
    path.read_bytes()
).hexdigest()

print(digest)
```

A matching hash establishes file identity relative to the recorded reference.

It does not independently establish scientific correctness or prove the authenticity of an untrusted reference manifest.

### Historical Verification Counts

| Research Day | Integrity Checks | Verified Artifact Hashes |
|---|---:|---:|
| Day 5 | 29 | 56 |
| Day 6 | 23 | See archived manifest |
| Day 7 | 41 | 63 |
| Day 8 | 39 | 66 |
| Day 9 | 42 | 73 |
| Day 10 | 33 | 69 |

These counts represent reported completion results or the corresponding notebook verification inventories.

The individual exported audit files remain the authoritative execution records.

Earlier research milestones may use different artifact structures and verification procedures.

### Historical Archive Audit

The final Day 10 audit investigates the availability and integrity of historical archives.

The audit explicitly distinguishes complete historical manifest verification from archive readability.

Missing historical evidence is not reconstructed and presented as if it were an original historical record.

### Dataset Integrity

Dataset reproducibility is supported through:

- Original dataset fingerprints.
- Historical split fingerprints.
- Controlled subset fingerprints.
- Unique sample identities.
- Training and validation separation.
- Preservation of official test indices.

[Dataset Documentation](../data/README.md)

### Model Integrity

Model reproducibility is supported through:

- Preserved trainable parameters.
- Architecture metadata.
- Optimizer state.
- Checkpoint metadata.
- Model restoration experiments.
- Prediction consistency checks.
- Model fingerprint verification.

[Model Directory](../models/)

### Source Integrity

Historical source modules are recovered and compared against their recorded fingerprints.

This reduces the risk of silently changing earlier implementations during later research milestones.

[Source Directory](../src/)

### Research Transparency

AI-assisted development and debugging were used during the research workflow.

The project preserves execution-generated experimental records, verification outputs and research limitations to support transparent interpretation of the reported findings.

---

## Reproducing the Experiments

### Original Research Environment

The original experimental workflow uses Google Colab with persistent Google Drive storage.

CPU execution is sufficient for the principal research experiments.

The full notebook workflow should be executed sequentially because later milestones recover artifacts produced by earlier milestones.

### Step 1 — Obtain the Repository

Download or clone the NeuralNetwork-FromScratch GitHub repository.

The repository contains:

- Research notebooks.
- Reusable source modules.
- Experimental artifacts.
- Research figures.
- Dataset metadata.
- Model checkpoints.
- Application source code.

### Step 2 — Prepare the Research Environment

Open the first research notebook in Google Colab.

Select a CPU runtime.

Install the dependencies specified in the corresponding notebook.

Common research dependencies include:

```bash
python -m pip install numpy pandas matplotlib pillow tabulate threadpoolctl
```

PyTorch is additionally required for Day 9.

Streamlit is required for the final application experiments.

Use the notebook-specific dependency installation instructions when reproducing the original Colab workflow.

### Step 3 — Prepare Persistent Storage

The original research workflow uses a project directory resembling:

    /content/drive/MyDrive/NeuralNetwork-FromScratch/
    |
    |-- Day01/
    |-- Day02/
    |-- Day03/
    |-- Day04/
    |-- Day05/
    |-- Day06/
    |-- Day07/
    |-- Day08/
    |-- Day09/
    |-- Day10/
    |
    `-- datasets/
        `-- MNIST/
            `-- mnist.npz

Later notebooks expect the corresponding historical research archives and completion records to be available.

### Step 4 — Execute Research Notebooks Sequentially

| Order | Notebook |
|---|---|
| 1 | 01_mathematical_foundations_and_artificial_neurons.ipynb |
| 2 | 02_activation_functions_and_forward_propagation.ipynb |
| 3 | 03_loss_functions_and_numerical_gradient_checking.ipynb |
| 4 | 04_backpropagation_from_first_principles.ipynb |
| 5 | 05_gradient_descent_and_optimization_algorithms.ipynb |
| 6 | 06_complete_trainable_multilayer_neural_network.ipynb |
| 7 | 07_mnist_handwritten_digit_classification.ipynb |
| 8 | 08_hyperparameter_tuning_and_regularization.ipynb |
| 9 | 09_pytorch_comparison_and_error_analysis.ipynb |
| 10 | 10_final_reproducibility_audit_and_application.ipynb |

[Research Notebook Directory](../notebooks/)

### Step 5 — Preserve Historical Archives

Completed research archives should be retained in persistent storage.

The later milestones recover historical source modules, dataset manifests and checkpoints from these archives.

Preserve the corresponding experiment completion records.

### Step 6 — Recover Interrupted Training

Where supported by the notebook, retain the original run identifier.

Persistent epoch checkpoints allow completed training work to be recovered.

Before resuming, verify that the recovered checkpoint corresponds to the intended:

- Dataset.
- Experimental split.
- Architecture.
- Optimizer configuration.
- Research configuration.
- Completed epoch.

Do not combine checkpoints from incompatible experimental runs.

### Step 7 — Verify Dataset Identity

Recover the original MNIST dataset archive.

Compare its SHA-256 fingerprint against the recorded historical provenance.

Recover the original split manifests.

Do not generate replacement random splits when attempting to reproduce the original historical experiments.

### Step 8 — Review Generated Results

Inspect the generated:

- Training histories.
- Validation metrics.
- Numerical verification results.
- Test metrics.
- Classification error records.
- Research visualizations.
- Model restoration results.
- Integrity audits.

Investigate failed verification checks before treating an experiment as completed.

### Step 9 — Verify Research Artifacts

The following example verifies a flat research export directory against its artifact integrity manifest.

```python
import hashlib
from pathlib import Path

import pandas as pd

EXPORT_DIR = Path("exports")

manifest = pd.read_csv(
    EXPORT_DIR / "artifact_integrity_manifest.csv"
)

assert manifest["filename"].is_unique

assert manifest["sha256"].str.fullmatch(
    r"[0-9a-fA-F]{64}"
).all()

failed = []

for row in manifest.itertuples(index=False):

    path = EXPORT_DIR / row.filename

    if not path.is_file():

        failed.append({
            "filename": row.filename,
            "reason": "Missing artifact"
        })

        continue

    actual_hash = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    if actual_hash != str(row.sha256).lower():

        failed.append({
            "filename": row.filename,
            "reason": "SHA-256 mismatch"
        })

if failed:

    for item in failed:
        print(item)

    raise RuntimeError(
        "Artifact verification failed."
    )

print(
    "Verified artifact hashes:",
    len(manifest)
)

print("Artifact integrity: PASS")
```

This example expects the original flat export structure.

The GitHub repository distributes artifacts among experiments, figures, models, data, source and application directories.

Therefore, the original archive should be extracted before applying this flat-directory verification procedure.

### Step 10 — Verify a Complete Research Archive

```python
import hashlib
import zipfile

import pandas as pd

archive_path = (
    "neural_network_day10_exports.zip"
)

with zipfile.ZipFile(archive_path) as archive:

    assert archive.testzip() is None

    names = archive.namelist()

    assert len(names) == len(set(names))

    manifest = pd.read_csv(
        archive.open(
            "artifact_integrity_manifest.csv"
        )
    )

    assert manifest["filename"].is_unique

    expected_members = (
        set(manifest["filename"])
        | {"artifact_integrity_manifest.csv"}
    )

    assert set(names) == expected_members

    for row in manifest.itertuples(index=False):

        actual_hash = hashlib.sha256(
            archive.read(row.filename)
        ).hexdigest()

        assert actual_hash == (
            str(row.sha256).lower()
        ), row.filename

print("Research archive: VERIFIED")
```

For stronger historical verification, the complete archive fingerprint should additionally be compared against the separately preserved experiment completion record.

### Step 11 — Run the Final Application

The final application can be executed without repeating the historical training experiments.

Install the pinned application dependencies from the repository root.

```bash
python -m pip install -r requirements.txt
```

Launch the application:

```bash
python -m streamlit run application/app.py
```

Open:

http://localhost:8501

[Complete Application Documentation](../application/README.md)

### Reproducibility Considerations

Re-executing the experiments in a different environment may produce small numerical differences.

Timing measurements may vary substantially across hardware.

The principal reproducibility objective is to preserve the experimental conditions, data identity, implementation behaviour and documented verification criteria.

Bitwise identity across all hardware and software environments is not guaranteed.

---

## Research Limitations

### Limited Architecture Coverage

The principal MNIST experiments use fully connected neural networks.

Convolutional architectures are not investigated in the completed research programme.

### Synthetic Dataset Generalization

The early synthetic experiments provide controlled environments for mathematical and computational verification.

Their results do not establish equivalent performance on naturally occurring datasets.

### Limited Hyperparameter Search

Day 8 investigates twelve configurations.

The search does not establish globally optimal hyperparameters.

Interactions between all possible hyperparameter combinations are not investigated.

### Reduced Tuning Dataset

Hyperparameter ranking uses a 10,000-image training subset.

Configuration rankings may differ when trained using the complete dataset.

### Unequal Optimizer Update Counts

Different batch sizes produce different numbers of optimizer updates per epoch.

Therefore, fixed-epoch batch-size comparisons do not isolate batch size from optimizer update count.

### Limited Training Duration

The tuning and controlled framework experiments use five training epochs.

These experiments do not establish eventual convergence behaviour under longer training schedules.

### Single Principal Random Seed

The principal experiments use a fixed random seed.

The project does not establish comprehensive statistical robustness across independent random initializations.

### Repeated Validation Usage

Validation data is used repeatedly during hyperparameter and checkpoint selection.

Repeated selection can introduce validation-specific bias.

### Repeated Test Benchmark Usage

The official MNIST test partition is evaluated across multiple research milestones.

Although it is excluded from gradient-based training and explicit model selection, repeated benchmark evaluation limits its independence.

### Historical Benchmark Comparability

Days 7 and 8 use full-dataset training.

Day 9 uses a reduced training subset.

Historical performance differences cannot be attributed exclusively to framework choice or regularization.

### Numerical Verification Scope

Agreement with numerical differentiation and PyTorch supports correctness for the tested operations.

It does not establish universal correctness for all possible inputs, architectures or numerical conditions.

### Dropout Comparison Scope

The independent dropout experiment uses identical fixed masks.

It does not compare the complete random-number generation behaviour of NumPy and PyTorch.

### Computational Benchmark Limitations

CPU performance measurements depend on:

- Hardware.
- Numerical libraries.
- Thread configuration.
- Runtime conditions.
- Batch size.
- Numerical precision.
- Implementation overhead.

The results do not establish universal framework performance rankings.

### Statistical Significance

The principal framework and hyperparameter comparisons are descriptive.

Comprehensive statistical significance testing is not performed.

### Historical Evidence Availability

Historical verification depends on the availability of original archives, manifests and completion records.

Readable legacy archives without manifests cannot automatically be classified as fully historically hash-verified.

### Application Generalization

The final application is trained on MNIST.

Real-world uploaded handwriting may differ in lighting, orientation, stroke thickness, background complexity and writing style.

### Application Testing Coverage

The final experiments verify preprocessing, inference, input rejection and Streamlit startup.

They do not establish complete browser interaction coverage or production deployment readiness.

### Confidence Calibration

A high predicted probability does not guarantee a correct classification.

### External Benchmark Coverage

The research does not include a large independent collection of newly captured handwriting.

No state-of-the-art performance claim is made.

---

## Future Experimental Research

Potential extensions include:

### Mathematical and Numerical Research

- Expanded finite-difference verification.
- Additional activation function investigations.
- Higher-order derivative analysis.
- Gradient propagation through deeper architectures.
- Numerical stability under extreme input values.
- Float32 training verification.
- Mixed-precision experiments.

### Optimization Research

- Learning rate scheduling.
- Additional optimizer implementations.
- Decoupled weight decay.
- Optimizer convergence under equal update budgets.
- Gradient noise investigation.
- Multi-seed optimizer comparisons.

### Architecture Research

- Convolutional neural networks from scratch.
- Batch normalization.
- Residual connections.
- Alternative initialization strategies.
- Deeper neural networks.
- Parameter efficiency comparisons.

### Regularization Research

- Expanded L2 coefficient searches.
- Additional dropout configurations.
- Data augmentation.
- Combined regularization experiments.
- Multi-seed generalization analysis.

### Dataset Research

- Independent external handwriting evaluation.
- Fashion-MNIST classification.
- Extended handwritten character recognition.
- Near-duplicate image investigation.
- Dataset shift experiments.
- Independent final holdout evaluation.

### Independent Verification

- Additional PyTorch architecture comparisons.
- Broader randomized parameter initialization tests.
- Multi-seed framework comparisons.
- GPU-based reference benchmarking.
- Automated regression testing.
- Continuous integration.

### Application Research

- Interactive digit drawing.
- Improved foreground segmentation.
- Center-of-mass digit alignment.
- Multi-digit recognition.
- Out-of-distribution input detection.
- Confidence calibration.
- Model compression.
- Public application deployment.
- Expanded application interaction testing.

These are proposed research directions rather than completed experiments.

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

### Weight Initialization

Glorot, X., and Bengio, Y. (2010).

Understanding the difficulty of training deep feedforward neural networks.

https://proceedings.mlr.press/v9/glorot10a.html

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

### NumPy Documentation

https://numpy.org/doc/

### PyTorch Documentation

https://docs.pytorch.org/

### PyTorch Automatic Differentiation

https://docs.pytorch.org/docs/stable/autograd.html

### Streamlit Documentation

https://docs.streamlit.io/

### Python Documentation

https://docs.python.org/3/

### Matplotlib Documentation

https://matplotlib.org/stable/

---

## Related Project Documentation

| Documentation | Description |
|---|---|
| [Main README](../README.md) | Complete project overview |
| [Dataset Documentation](../data/README.md) | Dataset provenance and experimental partitions |
| [Research Figures](../figures/) | Experimental visualizations |
| [Model Checkpoints](../models/) | Preserved trained models |
| [Source Modules](../src/) | Reusable neural network implementations |
| [Research Notebooks](../notebooks/) | Sequential research execution |
| [Application Documentation](../application/README.md) | Installation and standalone inference |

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
- Scientific computing.
- Experimental methodology.
- Reproducible artificial intelligence research.

### Research Portfolio

NeuralNetwork-FromScratch forms part of an independent artificial intelligence learning and research portfolio.

The project complements HausaBridge, a Hausa–English machine translation research project investigating low-resource natural language processing.

Together, the projects investigate mathematical foundations, machine learning implementation, experimental evaluation and practical artificial intelligence applications.

---

## License

See the repository's [LICENSE](../LICENSE) file for applicable licensing terms.

Third-party datasets, software libraries and referenced research materials remain subject to their respective licenses and usage conditions.

---

## Experimental Research Status

**Completed — Days 1–10**

The completed experimental research programme includes:

- Mathematical foundations.
- Artificial neuron computations.
- Activation function investigation.
- Multilayer forward propagation.
- Loss function implementation.
- Numerical gradient checking.
- Manual backpropagation.
- Gradient-based optimization.
- Complete neural network training.
- Synthetic nonlinear classification.
- MNIST handwritten digit classification.
- Hyperparameter tuning.
- L2 regularization.
- Inverted dropout.
- Independent PyTorch verification.
- Numerical precision investigation.
- Classification error analysis.
- Computational performance benchmarking.
- Historical reproducibility auditing.
- Model checkpoint restoration.
- Standalone application inference.

The experimental artifacts preserve the measured results, configurations, verification records and research limitations.

---

## Final Research Statement

NeuralNetwork-FromScratch demonstrates a progressive investigation of artificial neural networks through mathematical implementation, controlled experimentation, independent numerical verification and practical application development.

The project emphasizes understanding how neural networks operate rather than relying exclusively on high-level abstractions.

Its principal contribution is an educational, modular and experimentally investigated NumPy neural network implementation supported by preserved research evidence.

The completed research programme provides a foundation for more advanced investigations into neural network architectures, optimization, computer vision and reproducible artificial intelligence.

---

**NeuralNetwork-FromScratch**

*Mathematical understanding. Controlled experimentation. Independent verification. Reproducible artificial intelligence.*

**Researcher: Darma**
