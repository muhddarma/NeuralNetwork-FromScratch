
# NeuralNetwork-FromScratch

### From Mathematical Foundations to a Working Handwritten Digit Recognition System

![Python](https://img.shields.io/badge/Python-3.x-blue)
![NumPy](https://img.shields.io/badge/NumPy-From%20Scratch-013243)
![PyTorch](https://img.shields.io/badge/PyTorch-Reference%20Verification-EE4C2C)
![Streamlit](https://img.shields.io/badge/Streamlit-Application-FF4B4B)
![Research](https://img.shields.io/badge/Research-10%20Milestones-success)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)
![Reproducibility](https://img.shields.io/badge/Reproducibility-SHA256-blue)

## Project Overview

NeuralNetwork-FromScratch is an educational artificial intelligence research project investigating how artificial neural networks operate at the mathematical, computational and experimental levels.

Rather than relying on high-level deep learning frameworks to construct and train the primary neural network, this project implements the fundamental components of neural networks directly using Python and NumPy.

The project progresses systematically from individual artificial neurons and mathematical foundations to multilayer neural networks, manual backpropagation, optimization algorithms, MNIST handwritten digit classification, regularization, hyperparameter tuning and independent numerical verification against PyTorch.

The final deliverable is a standalone handwritten digit recognition application powered by a trained NumPy neural network and presented through a Streamlit interface.

The research is organized into ten progressive milestones, with experimental results, reusable source modules, model checkpoints, research visualizations and integrity verification records preserved throughout the development process.

---

## Table of Contents

- [Research Motivation](#research-motivation)
- [Research Objectives](#research-objectives)
- [Project Highlights](#project-highlights)
- [Research Questions](#research-questions)
- [Research Roadmap](#research-roadmap)
- [Mathematical Foundations](#mathematical-foundations)
- [Neural Network Architecture](#neural-network-architecture)
- [Dataset](#dataset)
- [Experimental Methodology](#experimental-methodology)
- [Research Results](#research-results)
- [Independent PyTorch Verification](#independent-pytorch-verification)
- [Final Handwritten Digit Recognition Application](#final-handwritten-digit-recognition-application)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Running the Application](#running-the-application)
- [Programmatic Inference](#programmatic-inference)
- [Reusable Source Modules](#reusable-source-modules)
- [Research Visualizations](#research-visualizations)
- [Research Integrity and Reproducibility](#research-integrity-and-reproducibility)
- [Research Limitations](#research-limitations)
- [Future Research Directions](#future-research-directions)
- [Skills Developed](#skills-developed)
- [References](#references)
- [Author](#author)
- [License](#license)

---

## Research Motivation

Modern deep learning frameworks make it possible to construct sophisticated neural networks with relatively few lines of code.

However, these abstractions can conceal the mathematical operations responsible for learning, optimization and prediction.

This project was motivated by a desire to understand what happens beneath those abstractions.

The central goal was to investigate how neural networks learn by implementing their essential mathematical and computational operations directly, rather than treating neural networks as black-box systems.

The research emphasizes:

- Mathematical understanding.
- Implementation from first principles.
- Numerical correctness.
- Experimental investigation.
- Scientific reproducibility.
- Independent verification.
- Practical artificial intelligence applications.

The project also forms part of a broader independent AI research portfolio focused on developing foundational knowledge in machine learning and artificial intelligence.

---

## Research Objectives

The principal research objectives were to:

1. Understand the mathematical foundations of artificial neural networks.
2. Implement artificial neurons using NumPy.
3. Investigate activation functions and their derivatives.
4. Implement multilayer forward propagation.
5. Implement loss functions from first principles.
6. Verify analytical gradients using numerical differentiation.
7. Implement manual backpropagation.
8. Investigate gradient-based optimization algorithms.
9. Construct a complete reusable neural network.
10. Train the network on synthetic classification problems.
11. Implement checkpointing and early stopping.
12. Apply the network to MNIST handwritten digit classification.
13. Investigate hyperparameter sensitivity.
14. Implement L2 regularization and inverted dropout.
15. Compare numerical computations against PyTorch.
16. Investigate classification errors and computational performance.
17. Preserve reproducible research artifacts.
18. Build a standalone handwritten digit recognition application.

---

## Project Highlights

| Component | Description |
|---|---|
| Research programme | 10 progressive research milestones |
| Primary implementation | Python and NumPy |
| Neural network training | Manual forward propagation and backpropagation |
| Optimization | Custom gradient-based optimization algorithms |
| Regularization | L2 regularization and inverted dropout |
| Benchmark dataset | MNIST handwritten digits |
| Official dataset size | 70,000 images |
| Full experimental training split | 55,000 images |
| Validation split | 5,000 images |
| Official test split | 10,000 images |
| Hyperparameter experiments | 12 configurations |
| Hyperparameter tuning records | 60 epoch records |
| Independent reference | PyTorch |
| Randomized gradient comparisons | 80 |
| Independent Adam update comparisons | 20 |
| Controlled framework training updates | 395 per implementation |
| Reusable Python modules | 19 |
| Individual application inference checks | 100 |
| Application input validation tests | 10 |
| Final research integrity checks | 33 |
| Final Day 10 artifact hashes | 69 |
| Final application | Streamlit |
| Inference framework | NumPy |
| GPU requirement | None |

Measured accuracy, loss, latency and other experimental outcomes are preserved in the corresponding research artifacts.

---

## Research Questions

The project investigates the following questions:

1. How can an artificial neural network be implemented directly using mathematical operations and NumPy?

2. How do different activation functions affect neural network behaviour?

3. How can analytical gradients be independently verified?

4. How does backpropagation propagate learning signals through multiple layers?

5. How do different optimization algorithms affect convergence?

6. Can a manually implemented neural network learn meaningful classification boundaries?

7. How effectively can a fully connected NumPy neural network classify handwritten digits?

8. How do learning rate, batch size, network architecture and regularization affect generalization?

9. Do independently implemented forward propagation, gradients and optimizer updates agree with PyTorch?

10. Can the trained model be restored and used in a standalone application without relying on a deep learning framework for inference?

---

## Research Roadmap

The project is divided into ten research milestones.

| Day | Research Milestone | Principal Focus | Status |
|---|---|---|---|
| 1 | Mathematical Foundations and Artificial Neurons | Linear algebra, weighted sums, artificial neurons and perceptrons | Completed |
| 2 | Activation Functions and Forward Propagation | Nonlinear activation functions and multilayer computations | Completed |
| 3 | Loss Functions and Numerical Gradient Checking | Objective functions and finite-difference verification | Completed |
| 4 | Backpropagation from First Principles | Chain rule and manual gradient propagation | Completed |
| 5 | Gradient Descent and Optimization Algorithms | Optimizer implementation and convergence analysis | Completed |
| 6 | Complete Trainable Multilayer Neural Network | End-to-end training, early stopping and checkpointing | Completed |
| 7 | MNIST Handwritten Digit Classification | Multiclass image classification and evaluation | Completed |
| 8 | Hyperparameter Tuning and Regularization | Controlled experiments, L2 and dropout | Completed |
| 9 | PyTorch Comparison and Error Analysis | Independent numerical and computational verification | Completed |
| 10 | Final Reproducibility Audit and Application | Historical verification, model restoration and deployment-ready application | Completed |

### Day 1 — Mathematical Foundations and Artificial Neurons

The first milestone established the mathematical foundations required for neural network implementation.

Research activities included:

- Scalar and vector operations.
- Matrix operations.
- Dot products.
- Weighted sums.
- Bias terms.
- Artificial neuron computations.
- Perceptron implementation.
- Elementary classification behaviour.

The objective was to understand how mathematical operations can transform input features into predictions.

[Day 1 Notebook](notebooks/01_mathematical_foundations_and_artificial_neurons.ipynb)

[Day 1 Experiments](experiments/mathematical_foundations/)

### Day 2 — Activation Functions and Forward Propagation

The second milestone investigated how nonlinear activation functions allow neural networks to represent more complex relationships.

Research activities included:

- Activation function implementation.
- Activation function derivatives.
- Numerical stability.
- Weight initialization.
- Dense neural network layers.
- Multilayer forward propagation.
- Intermediate activation analysis.
- Parameter accounting.

Reusable neural network components were introduced and preserved for subsequent research.

[Day 2 Notebook](notebooks/02_activation_functions_and_forward_propagation.ipynb)

[Day 2 Experiments](experiments/activation_functions_and_forward_propagation/)

### Day 3 — Loss Functions and Numerical Gradient Checking

The third milestone investigated objective functions and the numerical verification of derivatives.

Research activities included:

- Mean squared error.
- Binary cross-entropy.
- Categorical cross-entropy.
- Numerically stable loss calculations.
- Analytical derivatives.
- Finite-difference gradient approximation.
- Gradient error analysis.
- Numerical verification.

Gradient checking provided an independent method for investigating whether analytical derivatives were correctly implemented.

[Day 3 Notebook](notebooks/03_loss_functions_and_numerical_gradient_checking.ipynb)

[Day 3 Experiments](experiments/loss_functions_and_gradient_checking/)

### Day 4 — Backpropagation from First Principles

The fourth milestone implemented the backward propagation of gradients through multilayer neural networks.

Research activities included:

- Chain rule implementation.
- Activation derivatives.
- Weight gradients.
- Bias gradients.
- Layer-wise gradient propagation.
- Manual backpropagation.
- Numerical gradient verification.
- Gradient behaviour analysis.

The implementation avoided automatic differentiation for the primary NumPy neural network.

[Day 4 Notebook](notebooks/04_backpropagation_from_first_principles.ipynb)

[Day 4 Experiments](experiments/backpropagation_from_first_principles/)

### Day 5 — Gradient Descent and Optimization Algorithms

The fifth milestone investigated how optimization algorithms update neural network parameters.

Research activities included:

- Gradient descent.
- Momentum-based optimization.
- Adaptive optimization.
- Adam optimization.
- Gradient clipping.
- Learning rate investigation.
- Optimizer equation verification.
- Convergence analysis.
- Model restoration.

Six trained experimental models were preserved and investigated.

The reported Day 5 final audit passed 29 integrity checks and verified 56 artifact hashes.

[Day 5 Notebook](notebooks/05_gradient_descent_and_optimization_algorithms.ipynb)

[Day 5 Experiments](experiments/gradient_descent_and_optimization/)

### Day 6 — Complete Trainable Multilayer Neural Network

The sixth milestone integrated the previously developed components into a complete trainable neural network.

Research activities included:

- Synthetic nonlinear classification.
- Reproducible dataset splitting.
- Mini-batch training.
- Training and validation loss monitoring.
- Early stopping.
- Persistent checkpointing.
- Best-model restoration.
- Training reproducibility.
- Classification evaluation.
- Standalone source execution.

The experimental dataset contained:

| Split | Samples |
|---|---:|
| Training | 600 |
| Validation | 150 |
| Test | 150 |
| Total | 900 |

This milestone established the reusable training infrastructure required for the subsequent MNIST experiments.

[Day 6 Notebook](notebooks/06_complete_trainable_multilayer_neural_network.ipynb)

[Day 6 Experiments](experiments/complete_trainable_neural_network/)

### Day 7 — MNIST Handwritten Digit Classification

The seventh milestone applied the NumPy neural network to the MNIST handwritten digit classification benchmark.

Research activities included:

- MNIST dataset acquisition.
- Dataset fingerprinting.
- Image normalization.
- Stratified dataset splitting.
- Exact image overlap investigation.
- Multiclass neural network training.
- Adam optimization.
- Persistent epoch checkpointing.
- Best validation checkpoint restoration.
- Official test evaluation.
- Confusion matrix analysis.
- Per-class classification metrics.
- Prediction confidence analysis.
- Individual digit inference.

The principal network architecture was:

    784 → 128 → 64 → 10

The architecture contained 109,386 trainable parameters.

The reported Day 7 research audit passed 41 integrity checks and verified 63 artifact hashes.

![MNIST Sample Images](figures/day07_mnist_sample_images.png)

![MNIST Training Loss](figures/day07_training_validation_loss.png)

![MNIST Confusion Matrix](figures/day07_test_confusion_matrix.png)

[Day 7 Notebook](notebooks/07_mnist_handwritten_digit_classification.ipynb)

[Day 7 Experiments](experiments/mnist_handwritten_digit_classification/)

### Day 8 — Hyperparameter Tuning and Regularization

The eighth milestone investigated the effects of hyperparameters and regularization on neural network performance.

Twelve controlled configurations were evaluated:

| Configuration | Principal Modification |
|---|---|
| Baseline | Reference configuration |
| Low learning rate | Learning rate of 0.0003 |
| High learning rate | Learning rate of 0.003 |
| Small batch | Batch size of 64 |
| Large batch | Batch size of 256 |
| Narrow network | Reduced hidden layer widths |
| Shallow network | Reduced network depth |
| Small L2 | L2 coefficient of 0.0001 |
| Medium L2 | L2 coefficient of 0.001 |
| Dropout 20% | Dropout rate of 0.2 |
| Dropout 40% | Dropout rate of 0.4 |
| Combined regularization | L2 and dropout |

Each configuration was investigated using a fixed, balanced 10,000-image training subset.

Five epochs were executed per tuning configuration, producing 60 tuning epoch records.

Hyperparameter selection was based on validation cross-entropy rather than official test accuracy.

The selected configuration was subsequently trained using the full 55,000-image training split.

Regularization was investigated without assuming that it must necessarily improve classification accuracy.

![Hyperparameter Ranking](figures/day08_hyperparameter_ranking.png)

![Regularization Comparison](figures/day08_regularization_comparison.png)

![Generalization Gap](figures/day08_generalization_gap.png)

[Day 8 Notebook](notebooks/08_hyperparameter_tuning_and_regularization.ipynb)

[Day 8 Experiments](experiments/hyperparameter_tuning_and_regularization/)

### Day 9 — PyTorch Comparison and Error Analysis

The ninth milestone independently investigated the numerical correctness of the NumPy implementation using PyTorch as a reference.

The comparison included:

- Identical initial model parameters.
- Forward propagation.
- Output logits.
- Softmax probabilities.
- Categorical cross-entropy.
- Manual gradients versus automatic differentiation.
- Randomized gradient verification.
- L2 regularization.
- Fixed-mask inverted dropout.
- Adam parameter updates.
- Gradient clipping.
- Controlled training trajectories.
- Official test predictions.
- Classification error overlap.
- Numerical precision.
- Computational performance.
- Model and optimizer restoration.

Both principal comparison models used:

- The same architecture.
- The same initial parameters.
- The same 10,000 training images.
- The same batch ordering.
- The same learning rate.
- The same batch size.
- Float64 numerical precision.
- Five training epochs.

The independent experiments included 80 randomized parameter-gradient comparisons and 20 Adam update comparisons.

Each framework completed 395 optimizer updates during the controlled training comparison.

The reported Day 9 research audit passed all automated integrity checks and verified 73 artifact hashes.

![Forward Propagation Comparison](figures/day09_forward_comparison.png)

![Gradient Comparison](figures/day09_gradient_comparison.png)

![Adam Update Comparison](figures/day09_adam_update_comparison.png)

![Framework Accuracy Comparison](figures/day09_test_accuracy_comparison.png)

[Day 9 Notebook](notebooks/09_pytorch_comparison_and_error_analysis.ipynb)

[Day 9 Experiments](experiments/pytorch_comparison_and_error_analysis/)

### Day 10 — Final Reproducibility Audit and Application

The final milestone consolidated the complete research programme into a reusable application and documented the historical experimental evidence.

Research activities included:

- Historical archive auditing.
- Historical artifact fingerprint verification.
- Recovery of seventeen historical source modules.
- Restoration of the Day 7 and Day 8 trained models.
- Validation-based application model selection.
- Historical metric reproduction.
- Final model evaluation.
- Handwritten image preprocessing.
- Application input validation.
- Standalone inference verification.
- Streamlit application startup testing.
- Model fingerprint rejection testing.
- Application inference benchmarking.
- Final research documentation.
- Research and application archive packaging.

Two additional reusable source modules were introduced, bringing the total to nineteen.

The final application was tested through:

- Five image preprocessing checks.
- Ten invalid input checks.
- One hundred individual inference consistency checks.
- Ten transformed-image inference checks.
- Standalone Python execution.
- Automated Streamlit startup verification.
- Thirty inference timing trials.

The final Day 10 notebook defines 33 integrity checks and a 69-artifact SHA-256 manifest.

Historical archive verification coverage is reported separately in the final audit rather than inferred from successful application testing.

![Historical Artifact Verification](figures/day10_historical_artifact_verification.png)

![Final Application Predictions](figures/day10_application_digit_predictions.png)

![Application Preprocessing](figures/day10_application_preprocessing_pipeline.png)

[Day 10 Notebook](notebooks/10_final_reproducibility_audit_and_application.ipynb)

[Day 10 Experiments](experiments/final_reproducibility_audit_and_application/)

---

## Mathematical Foundations

The project implements fundamental neural network equations directly using NumPy.

### Artificial Neuron

An artificial neuron computes a weighted combination of input features and a bias term.

$$
z = \sum_{i=1}^{n} w_i x_i + b
$$

The output is obtained by applying an activation function.

$$
a = f(z)
$$

### Dense Layer

For a batch of input samples, a dense layer is represented as:

$$
Z = XW + b
$$

$$
A = f(Z)
$$

Where:

- X represents the input matrix.
- W represents the weight matrix.
- b represents the bias vector.
- Z represents the preactivation values.
- A represents the resulting activations.

### ReLU Activation

$$
\operatorname{ReLU}(z)=\max(0,z)
$$

Its derivative is implemented as:

$$
\operatorname{ReLU}'(z)=
\begin{cases}
1 & z>0\\
0 & z\leq0
\end{cases}
$$

### Sigmoid Activation

$$
\sigma(z)=\frac{1}{1+e^{-z}}
$$

### Softmax Activation

Softmax converts output logits into a probability distribution.

$$
p_i=\frac{e^{z_i}}{\sum_{j=1}^{K}e^{z_j}}
$$

Numerically stable implementations subtract the maximum logit before exponentiation.

### Categorical Cross-Entropy

For multiclass classification:

$$
L=-\frac{1}{N}
\sum_{i=1}^{N}
\sum_{j=1}^{K}
y_{ij}\log(p_{ij})
$$

Where N is the number of samples and K is the number of classes.

### Backpropagation

The chain rule is used to propagate gradients through the network.

For a dense layer:

$$
\frac{\partial L}{\partial W}
=A_{\text{previous}}^T
\frac{\partial L}{\partial Z}
$$

$$
\frac{\partial L}{\partial b}
=\sum_i\frac{\partial L}{\partial Z_i}
$$

$$
\frac{\partial L}{\partial A_{\text{previous}}}
=\frac{\partial L}{\partial Z}W^T
$$

The implementation explicitly computes these operations without automatic differentiation.

### Numerical Gradient Checking

Analytical gradients are investigated using the central finite-difference approximation.

$$
\frac{\partial L}{\partial \theta}
\approx
\frac{L(\theta+\epsilon)-L(\theta-\epsilon)}
{2\epsilon}
$$

The numerical and analytical gradients are compared using documented error measurements and tolerances.

### Gradient Descent

$$
\theta_{t+1}
=
\theta_t-\eta\nabla_\theta L
$$

Where:

- θ represents the trainable parameters.
- η represents the learning rate.
- The gradient represents the direction of local loss increase.

### Adam Optimization

Adam maintains moving estimates of the first and second moments of the gradients.

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t
$$

$$
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2
$$

Bias-corrected estimates are computed as:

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
-\eta
\frac{\hat{m}_t}
{\sqrt{\hat{v}_t}+\epsilon}
$$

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

The corresponding weight gradient becomes:

$$
\nabla_W L_{\text{total}}
=
\nabla_W L_{\text{data}}
+\lambda W
$$

### Inverted Dropout

During training, hidden activations are multiplied by a randomly sampled mask.

$$
\tilde{a}
=
\frac{m\odot a}{1-p}
$$

Where:

- p represents the dropout probability.
- m represents a Bernoulli mask.
- The scaling preserves expected activation magnitude.

Dropout is disabled during validation and inference.

---

## Neural Network Architecture

The principal Day 7 and Day 9 MNIST architecture consists of:

    Input Layer
    784 features
          |
          v
    Hidden Layer 1
    128 neurons — ReLU
          |
          v
    Hidden Layer 2
    64 neurons — ReLU
          |
          v
    Output Layer
    10 neurons — Softmax
          |
          v
    Predicted digit: 0–9

### Parameter Accounting

| Layer | Weights | Biases | Total |
|---|---:|---:|---:|
| Input to hidden layer 1 | 100,352 | 128 | 100,480 |
| Hidden layer 1 to hidden layer 2 | 8,192 | 64 | 8,256 |
| Hidden layer 2 to output | 640 | 10 | 650 |
| Total | 109,184 | 202 | 109,386 |

Alternative architectures were investigated during Day 8.

The final application architecture is determined by the validation-selected checkpoint and is recorded in:

[Application Configuration](application/application_config.json)

The final application is not assumed to use the original architecture if a different configuration was selected experimentally.

---

## Dataset

### MNIST Handwritten Digit Dataset

MNIST is a widely used benchmark dataset containing grayscale images of handwritten digits.

| Dataset property | Value |
|---|---|
| Official training images | 60,000 |
| Official test images | 10,000 |
| Total images | 70,000 |
| Image dimensions | 28 × 28 pixels |
| Input features | 784 |
| Number of classes | 10 |
| Original pixel range | 0–255 |
| Normalized pixel range | 0–1 |

![MNIST Examples](figures/day07_mnist_sample_images.png)

### Experimental Data Splits

The official training partition was divided into training and validation subsets.

| Experimental split | Samples | Purpose |
|---|---:|---|
| Training | 55,000 | Model parameter optimization |
| Validation | 5,000 | Model selection and early stopping |
| Official test | 10,000 | Benchmark evaluation |

The validation split contains 500 samples from each digit class.

### Controlled Research Subset

Days 8 and 9 use a balanced subset of the original training split.

| Property | Value |
|---|---:|
| Total subset samples | 10,000 |
| Digit classes | 10 |
| Samples per digit | 1,000 |

The subset does not include validation or official test samples.

### Image Normalization

Original grayscale pixels are converted to floating-point values and normalized.

$$
x_{\text{normalized}}=\frac{x}{255}
$$

Each image is flattened into a vector containing 784 features.

### Dataset Provenance

The MNIST dataset was obtained from:

https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz

The raw dataset is not duplicated in this repository.

Dataset fingerprints, split manifests and subset indices are preserved to support reproducibility.

Relevant files include:

- [Day 7 Dataset Provenance](data/mnist/day07_dataset_provenance.json)
- [Day 7 Split Manifest](data/mnist/day07_mnist_split_manifest.csv)
- [Day 8 Tuning Subset](data/mnist/day08_tuning_subset_manifest.csv)
- [Day 9 Comparison Subset](data/mnist/day09_comparison_subset_manifest.csv)
- [Day 10 Dataset Provenance](data/mnist/day10_dataset_provenance.json)

The recorded dataset SHA-256 fingerprint establishes consistency with the downloaded experimental dataset. It is not presented as an independently authenticated publisher checksum.

---

## Experimental Methodology

The research follows a progressive experimental methodology.

### Implementation

Fundamental neural network operations are implemented directly using NumPy.

The primary implementation includes:

- Parameter initialization.
- Dense layers.
- Activation functions.
- Forward propagation.
- Loss functions.
- Manual backpropagation.
- Gradient clipping.
- Optimization.
- Training loops.
- Regularization.
- Model checkpointing.
- Evaluation.
- Inference.

### Mathematical Verification

Analytical gradients are compared with numerical finite-difference approximations.

Additional verification is performed using manually calculated expected values and independent PyTorch computations.

### Controlled Experiments

Experimental comparisons attempt to preserve relevant conditions, including:

- Dataset identity.
- Dataset split indices.
- Random seeds.
- Initial parameters.
- Training sample order.
- Numerical precision.
- Optimizer configuration.
- Evaluation methodology.

Where configurations differ intentionally, those differences are documented.

### Model Selection

Validation performance is used for:

- Early stopping.
- Best-checkpoint selection.
- Hyperparameter ranking.
- Final application model selection.

The official test partition is not used for gradient-based training.

Repeated benchmark evaluation across research milestones is acknowledged as a limitation.

### Evaluation Metrics

The project investigates:

- Classification accuracy.
- Cross-entropy loss.
- Precision.
- Recall.
- F1 score.
- Macro-averaged metrics.
- Weighted F1 score.
- Confusion matrices.
- Generalization gaps.
- Prediction confidence.
- Expected calibration error.
- Prediction agreement.
- Numerical gradient error.
- Inference latency.

### Persistent Checkpointing

Completed training epochs are preserved using persistent checkpoint files.

Checkpoint information may include:

- Model architecture.
- Trainable parameters.
- Optimizer state.
- Completed epoch.
- Training history.
- Experimental configuration.
- Dataset fingerprints.
- Split fingerprints.
- Random-number generator state.

The saved checkpoints allow completed training work to be restored without automatically repeating the entire training process.

---

## Research Results

The project preserves measured numerical results in structured research artifacts rather than relying exclusively on manually transcribed summary values.

### MNIST Classification Results

Day 7 establishes the principal full-dataset NumPy classification benchmark.

Results include:

- Test accuracy.
- Test cross-entropy.
- Macro precision.
- Macro recall.
- Macro F1.
- Weighted F1.
- Correct and incorrect prediction counts.
- Per-digit classification performance.
- Confidence calibration.

![Training and Validation Accuracy](figures/day07_training_validation_accuracy.png)

![Per-Class Performance](figures/day07_per_class_performance.png)

[Day 7 Final Test Metrics](experiments/mnist_handwritten_digit_classification/day07_final_test_metrics.csv)

### Hyperparameter and Regularization Results

Day 8 investigates twelve controlled configurations.

The selected configuration is determined by measured validation loss.

The research does not assume that increased model complexity or stronger regularization necessarily improves performance.

![Hyperparameter Ranking](figures/day08_hyperparameter_ranking.png)

![Benchmark Accuracy Comparison](figures/day08_benchmark_accuracy_comparison.png)

[Hyperparameter Results](experiments/hyperparameter_tuning_and_regularization/day08_hyperparameter_results.csv)

[Selected Hyperparameters](experiments/hyperparameter_tuning_and_regularization/day08_selected_hyperparameters.json)

[Day 8 Final Test Metrics](experiments/hyperparameter_tuning_and_regularization/day08_final_test_metrics.csv)

### Independent Framework Comparison Results

Day 9 compares the NumPy implementation against an equivalent PyTorch reference.

![Training Loss Comparison](figures/day09_training_loss_comparison.png)

![Validation Accuracy Comparison](figures/day09_validation_accuracy_comparison.png)

[Framework Test Metrics](experiments/pytorch_comparison_and_error_analysis/day09_framework_test_metrics.csv)

[Prediction Agreement](experiments/pytorch_comparison_and_error_analysis/day09_prediction_agreement.csv)

[Computational Performance](experiments/pytorch_comparison_and_error_analysis/day09_computational_performance_summary.csv)

### Final Application Model Results

The final application model is selected from the Day 7 and Day 8 full-dataset checkpoints using validation cross-entropy.

Historical test metrics are subsequently reproduced from the restored checkpoints.

The final benchmark includes all 10,000 official MNIST test images.

![Final Confusion Matrix](figures/day10_final_confusion_matrix.png)

![Final Per-Class Performance](figures/day10_final_per_class_performance.png)

The authoritative measured results are available in:

| Research artifact | Contents |
|---|---|
| [Final Project Summary](experiments/final_reproducibility_audit_and_application/day10_final_project_summary.json) | Selected model, benchmark results and final verification summary |
| [Final Test Metrics](experiments/final_reproducibility_audit_and_application/day10_final_test_metrics.csv) | Accuracy, loss and classification metrics |
| [Model Selection](experiments/final_reproducibility_audit_and_application/day10_candidate_validation_comparison.csv) | Validation-based candidate comparison |
| [Metric Reproduction](experiments/final_reproducibility_audit_and_application/day10_historical_metric_reproduction.csv) | Historical and restored benchmark results |
| [Final Test Predictions](experiments/final_reproducibility_audit_and_application/day10_final_test_predictions.csv) | Individual predictions and probabilities |
| [Final Research Conclusion](experiments/final_reproducibility_audit_and_application/notebook_conclusion.md) | Consolidated research findings and limitations |

No state-of-the-art performance claim is made.

---

## Independent PyTorch Verification

PyTorch is used as an independent numerical reference rather than as the primary neural network implementation.

The verification procedure constructs equivalent networks with identical initial parameters.

Because NumPy and PyTorch use different linear-layer weight orientations, the parameter transfer applies the required matrix transposition.

$$
W_{\text{PyTorch}}=W_{\text{NumPy}}^T
$$

The following operations are compared:

| Operation | Verification Method |
|---|---|
| Initial parameters | Exact array comparison |
| Forward propagation | Logit comparison |
| Softmax | Probability comparison |
| Cross-entropy | Numerical loss comparison |
| Backpropagation | PyTorch autograd |
| Randomized gradients | Repeated controlled comparisons |
| L2 regularization | Regularized objective and gradient comparison |
| Dropout | Identical fixed-mask comparison |
| Adam | Sequential parameter update comparison |
| Gradient clipping | Global norm clipping comparison |
| Training | Controlled paired training experiments |
| Inference | Prediction and probability agreement |

The principal numerical comparisons use:

- Absolute tolerance: 1e-9.
- Relative tolerance: 1e-7.

Gradient clipping uses a separately documented tolerance to accommodate implementation-specific numerical stabilization.

Longer training trajectories are analyzed descriptively because small floating-point differences may accumulate over repeated optimizer updates.

### Numerical Verification Figures

![Forward Comparison](figures/day09_forward_comparison.png)

![Gradient Comparison](figures/day09_gradient_comparison.png)

![Optimizer Comparison](figures/day09_adam_update_comparison.png)

These experiments provide evidence of numerical correctness for the tested operations and configurations.

They do not constitute a formal proof of correctness for every possible input.

---

## Final Handwritten Digit Recognition Application

The final application demonstrates practical use of the trained NumPy neural network.

The application is implemented using Streamlit and performs inference without requiring PyTorch.

### Application Features

- PNG and JPEG image uploads.
- Automatic background polarity detection.
- Manual background polarity selection.
- Grayscale image conversion.
- Foreground digit cropping.
- Proportional image resizing.
- MNIST-compatible image preprocessing.
- Single-digit classification.
- Prediction confidence.
- Ten-class probability visualization.
- Verified model checkpoint restoration.
- Invalid input rejection.
- CPU-based inference.

### Application Pipeline

    Uploaded PNG or JPEG
             |
             v
    Image Validation
             |
             v
    Grayscale Conversion
             |
             v
    Background Polarity Detection
             |
             v
    Foreground Cropping
             |
             v
    Proportional Resizing
             |
             v
    Centered 28 × 28 Image
             |
             v
    Pixel Normalization
             |
             v
    NumPy Neural Network
             |
             v
    Softmax Probabilities
             |
             v
    Predicted Digit and Confidence

### Preprocessing Demonstration

![Application Preprocessing](figures/day10_application_preprocessing_pipeline.png)

### Prediction Demonstration

![Digit Predictions](figures/day10_application_digit_predictions.png)

![Prediction Probabilities](figures/day10_application_probability_distribution.png)

### Application Verification

The final application research includes:

| Verification | Scope |
|---|---|
| Image preprocessing | 5 checks |
| Invalid input handling | 10 checks |
| Individual inference consistency | 100 samples |
| Transformed-image inference | 10 samples |
| Standalone inference | Fresh Python process |
| Streamlit execution | Automated startup test |
| Checkpoint integrity | SHA-256 fingerprint verification |
| Inference benchmarking | 30 timing trials |

Individual inference consistency verifies agreement with reference predictions. It does not imply that every tested image is classified correctly.

### Application Input Requirements

- Supported formats: PNG and JPEG.
- Maximum upload size: 5 MiB.
- Maximum image dimensions: 16 million pixels.
- One clearly visible handwritten digit.
- Plain contrasting background recommended.

The application is intended for educational and research demonstrations.

[Application Documentation](application/README.md)

---

## Repository Structure

    NeuralNetwork-FromScratch/
    |
    |-- .streamlit/
    |   `-- config.toml
    |
    |-- application/
    |   |-- app.py
    |   |-- application_config.json
    |   `-- README.md
    |
    |-- data/
    |   |-- synthetic_xor_day06.csv
    |   |-- mnist/
    |   `-- README.md
    |
    |-- experiments/
    |   |-- mathematical_foundations/
    |   |-- activation_functions_and_forward_propagation/
    |   |-- loss_functions_and_gradient_checking/
    |   |-- backpropagation_from_first_principles/
    |   |-- gradient_descent_and_optimization/
    |   |-- complete_trainable_neural_network/
    |   |-- mnist_handwritten_digit_classification/
    |   |-- hyperparameter_tuning_and_regularization/
    |   |-- pytorch_comparison_and_error_analysis/
    |   |-- final_reproducibility_audit_and_application/
    |   `-- README.md
    |
    |-- figures/
    |   |-- Days 1–10 research visualizations
    |   `-- README.md
    |
    |-- models/
    |   |-- day01_perceptron_parameters.json
    |   |-- day02_untrained_network_parameters.json
    |   |-- day04_untrained_network_parameters.json
    |   |-- day05_trained_optimizer_models.json
    |   |-- day06_best_model_checkpoint.json
    |   |-- day07_mnist_best_checkpoint.json
    |   |-- day08_selected_model_checkpoint.json
    |   |-- day09_numpy_comparison_checkpoint.json
    |   |-- day09_pytorch_comparison_checkpoint.pt
    |   |-- day10_application_model.json
    |   `-- README.md
    |
    |-- notebooks/
    |   |-- 01_mathematical_foundations_and_artificial_neurons.ipynb
    |   |-- 02_activation_functions_and_forward_propagation.ipynb
    |   |-- 03_loss_functions_and_numerical_gradient_checking.ipynb
    |   |-- 04_backpropagation_from_first_principles.ipynb
    |   |-- 05_gradient_descent_and_optimization_algorithms.ipynb
    |   |-- 06_complete_trainable_multilayer_neural_network.ipynb
    |   |-- 07_mnist_handwritten_digit_classification.ipynb
    |   |-- 08_hyperparameter_tuning_and_regularization.ipynb
    |   |-- 09_pytorch_comparison_and_error_analysis.ipynb
    |   |-- 10_final_reproducibility_audit_and_application.ipynb
    |   `-- README.md
    |
    |-- src/
    |   |-- activations.py
    |   |-- activation_backward.py
    |   |-- initialization.py
    |   |-- dense.py
    |   |-- network.py
    |   |-- losses.py
    |   |-- gradient_check.py
    |   |-- optimizers.py
    |   |-- gradient_clipping.py
    |   |-- training.py
    |   |-- checkpointing.py
    |   |-- evaluation.py
    |   |-- mnist_inference.py
    |   |-- regularization.py
    |   |-- regularized_network.py
    |   |-- regularized_training.py
    |   |-- pytorch_reference.py
    |   |-- image_preprocessing.py
    |   |-- application_inference.py
    |   `-- README.md
    |
    |-- .gitignore
    |-- LICENSE
    |-- requirements.txt
    `-- README.md

### Directory Documentation

| Directory | Description |
|---|---|
| [Notebooks](notebooks/) | Sequential research notebooks |
| [Experiments](experiments/) | Experimental results and research evidence |
| [Figures](figures/) | Research visualizations |
| [Models](models/) | Preserved model checkpoints |
| [Data](data/) | Dataset provenance and split metadata |
| [Source](src/) | Reusable neural network implementations |
| [Application](application/) | Standalone Streamlit application |

---

## Installation

### Prerequisites

- Python.
- pip.
- Git, if cloning the repository.
- A supported desktop operating system.
- CPU-based execution is sufficient.

A Python version compatible with the pinned dependencies in requirements.txt is recommended.

### Download the Repository

Download the repository using the GitHub Code menu or clone it using its HTTPS URL.

Open a terminal inside the repository root.

### Create a Virtual Environment

```bash
python -m venv .venv
```

### Windows Installation

Using PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Linux and macOS Installation

```bash
.venv/bin/python -m pip install --upgrade pip
```

```bash
.venv/bin/python -m pip install -r requirements.txt
```

### Principal Application Dependencies

| Library | Purpose |
|---|---|
| NumPy | Neural network inference |
| Pandas | Structured probability presentation |
| Pillow | Image loading and preprocessing |
| Streamlit | Interactive application interface |

The pinned application dependencies are recorded in:

[requirements.txt](requirements.txt)

### Research Notebook Dependencies

Additional research dependencies include:

- Matplotlib.
- Tabulate.
- Threadpoolctl.
- PyTorch.

PyTorch is required for the independent reference experiments, but not for the final NumPy inference application.

---

## Running the Application

Execute the following commands from the repository root.

### Windows

```powershell
.\.venv\Scripts\python.exe -m streamlit run application/app.py
```

### Linux and macOS

```bash
.venv/bin/python -m streamlit run application/app.py
```

Open the local application in your browser:

http://localhost:8501

### Using the Application

1. Write a single handwritten digit on a plain background.
2. Capture or scan the digit.
3. Save the image in PNG or JPEG format.
4. Upload the image to the application.
5. Select automatic or manual background polarity.
6. Inspect the processed 28 × 28 image.
7. Click Recognize digit.
8. Review the predicted digit and class probabilities.

The application does not retrain the neural network during execution.

The selected model is restored from:

    models/day10_application_model.json

The corresponding configuration is loaded from:

    application/application_config.json

The checkpoint SHA-256 fingerprint is verified before inference.

### Troubleshooting

#### Requirements file not found

Ensure the terminal is opened in the repository root, where requirements.txt is located.

#### Python syntax error when launching Streamlit

The Streamlit launch command is a terminal command.

Do not paste it directly into an ordinary Python code cell.

#### Model checkpoint not found

Verify that the models directory contains day10_application_model.json.

#### Checkpoint fingerprint mismatch

Restore the original verified model checkpoint and corresponding application configuration.

Do not change the recorded fingerprint merely to bypass verification.

#### Incorrect digit prediction

Try:

- A clearer handwritten digit.
- A plain contrasting background.
- A closely cropped image.
- Manual background polarity selection.

Benchmark accuracy does not guarantee correct classification of every uploaded image.

---

## Programmatic Inference

The application inference engine can also be used independently of Streamlit.

Execute the following Python example from the repository root.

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

model, configuration = load_application_model(
    ROOT / "models" /
    "day10_application_model.json",

    ROOT / "application" /
    "application_config.json"
)

image_bytes = Path("digit.png").read_bytes()

image = load_uploaded_image(image_bytes)

processed_image = prepare_uploaded_digit(
    image,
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
    result["confidence"]
)

print(
    "Class probabilities:",
    result["probabilities"]
)
```

Replace digit.png with the path to an existing handwritten digit image.

The output contains:

- Predicted digit.
- Model confidence.
- Ten class probabilities.

---

## Reusable Source Modules

The project contains nineteen reusable Python source modules.

| Module | Responsibility |
|---|---|
| activations.py | Neural network activation functions |
| activation_backward.py | Activation derivatives and backward computations |
| initialization.py | Neural network parameter initialization |
| dense.py | Fully connected neural network layers |
| network.py | Multilayer NumPy neural network |
| losses.py | Loss functions and associated gradients |
| gradient_check.py | Numerical gradient verification |
| optimizers.py | Gradient-based optimization algorithms |
| gradient_clipping.py | Gradient norm calculation and clipping |
| training.py | Mini-batch training and early stopping |
| checkpointing.py | Model and optimizer state preservation |
| evaluation.py | Multiclass evaluation and classification metrics |
| mnist_inference.py | MNIST-compatible digit inference |
| regularization.py | L2 regularization and inverted dropout |
| regularized_network.py | Regularization-capable neural network |
| regularized_training.py | Regularized training and evaluation |
| pytorch_reference.py | Independent PyTorch comparison utilities |
| image_preprocessing.py | Uploaded handwritten image preprocessing |
| application_inference.py | Verified model restoration and application inference |

Historical source modules are preserved and verified against recorded artifact fingerprints during later research milestones.

[Explore Source Code](src/)

---

## Research Visualizations

Research visualizations are generated from experimental outputs.

They support interpretation of:

- Mathematical functions.
- Activation behaviour.
- Gradient correctness.
- Optimizer convergence.
- Training loss.
- Validation accuracy.
- Classification performance.
- Hyperparameter sensitivity.
- Regularization.
- Generalization gaps.
- Numerical agreement.
- Classification errors.
- Computational performance.
- Historical verification.
- Application behaviour.

### Selected Visualizations

#### Training Convergence

![Training Convergence](figures/day07_training_validation_loss.png)

#### Hyperparameter Sensitivity

![Learning Rate Sensitivity](figures/day08_learning_rate_sensitivity.png)

#### Generalization Analysis

![Generalization Gap](figures/day08_generalization_gap.png)

#### Independent Gradient Verification

![Gradient Verification](figures/day09_gradient_comparison.png)

#### Computational Performance

![Inference Latency](figures/day09_inference_latency_comparison.png)

#### Final Model Selection

![Model Selection](figures/day10_model_selection_comparison.png)

#### Final Classification Performance

![Final Confusion Matrix](figures/day10_final_confusion_matrix.png)

[Explore All Research Figures](figures/)

---

## Research Integrity and Reproducibility

Research integrity is a central component of the project.

The research programme preserves structured experimental evidence rather than relying exclusively on final performance claims.

### Reproducibility Measures

- Documented random seeds.
- Experimental configuration records.
- Dataset fingerprints.
- Reproducible split manifests.
- Controlled training subsets.
- Persistent model checkpoints.
- Optimizer state preservation.
- Numerical gradient verification.
- Independent framework comparisons.
- Environment inventories.
- Research findings.
- Documented limitations.
- Artifact integrity manifests.

### SHA-256 Artifact Verification

Research artifacts are fingerprinted using SHA-256.

The verification process investigates:

1. File availability.
2. File readability.
3. Expected file structure.
4. Historical source identity.
5. Dataset identity.
6. Checkpoint identity.
7. Archive integrity.
8. Individual artifact hashes.

Matching hashes establish file identity relative to the recorded reference.

They do not independently establish scientific correctness.

### Historical Archive Audit

The Day 10 historical audit investigates research archives from Days 1–9.

Archive statuses distinguish between:

| Status | Interpretation |
|---|---|
| Verified | Historical manifest artifact hashes matched |
| Legacy readable | Archive readable without a historical manifest |
| Partial verification | Some archive members were not covered by the manifest |
| Missing | No corresponding archive was discovered |
| Failed | Archive or fingerprint verification failed |

The essential Day 7, Day 8 and Day 9 archives are required for the final model restoration and source recovery workflow.

Historical evidence gaps, where present, are preserved as limitations rather than replaced with fabricated historical records.

[Historical Archive Audit](experiments/final_reproducibility_audit_and_application/day10_historical_archive_audit.csv)

[Historical Artifact Inventory](experiments/final_reproducibility_audit_and_application/day10_historical_artifact_inventory.csv)

### Final Integrity Verification

The Day 10 research workflow includes:

| Verification target | Count |
|---|---:|
| Historical research days audited | 9 |
| Essential historical archives | 3 |
| Historical source modules | 17 |
| Total reusable source modules | 19 |
| Individual inference consistency checks | 100 |
| Invalid input checks | 10 |
| Final automated integrity checks | 33 |
| Final research CSV files | 29 |
| Final research figures | 10 |
| Final research artifact hashes | 69 |
| Complete research archive files | 70 |

The actual execution results are recorded in:

- [Final Integrity Audit](experiments/final_reproducibility_audit_and_application/day10_final_integrity_audit.csv)
- [Artifact Integrity Manifest](experiments/final_reproducibility_audit_and_application/artifact_integrity_manifest.csv)
- [Final Completion Record](experiments/final_reproducibility_audit_and_application/experiment_complete.json)

### Reproducing the Research

The research notebooks should be executed sequentially from Day 1 to Day 10.

Later notebooks recover verified historical source modules, dataset metadata and model checkpoints.

The original notebook workflow uses Google Colab and persistent Google Drive storage.

A compatible project directory and the required historical archives must be available when reproducing the complete notebook workflow.

The repository contains the exported source modules and experimental evidence.

Running the standalone application does not require repeating the historical training experiments.

Exact computational timing may vary across hardware and software environments.

---

## Research Limitations

The project acknowledges the following limitations.

### Model Architecture

The principal neural networks use fully connected layers.

Spatial image structure is not explicitly modeled through convolutional operations.

### Dataset Generalization

MNIST is a controlled handwritten digit benchmark.

Performance on MNIST does not establish equivalent performance on arbitrary photographs, unfamiliar handwriting or unrelated image datasets.

### Single-Digit Recognition

The final application recognizes one digit from 0 to 9.

It does not perform:

- Multi-digit number recognition.
- Handwritten sentence recognition.
- General optical character recognition.
- Reliable detection of arbitrary non-digit inputs.

### Hyperparameter Search

The research investigates a limited set of hyperparameter configurations.

It does not establish globally optimal hyperparameters.

### Random Seed Coverage

The principal training experiments use a fixed random seed.

Controlled reproducibility tests are included, but the research is not a comprehensive multi-seed statistical benchmark.

### Validation Selection

Repeated use of validation data during model selection may introduce selection bias.

### Benchmark Reuse

The official MNIST test partition is evaluated across several research milestones.

Consequently, it should not be treated as a completely untouched final benchmark for the entire research programme.

### Numerical Verification

Agreement with numerical differentiation and PyTorch provides evidence of correctness for tested conditions.

It does not constitute a formal mathematical proof covering all possible inputs.

### Computational Performance

CPU timing results depend on hardware, numerical libraries, thread configuration and runtime conditions.

The reported results do not establish universal framework performance rankings.

### Historical Evidence

The completeness of historical verification depends on the availability of original archives, manifests and completion records.

Any gaps are documented in the historical audit.

### Application Verification

Automated application startup and inference tests establish specific aspects of functionality.

They do not establish complete browser interaction coverage or production deployment readiness.

### Prediction Confidence

Softmax confidence is a model-generated probability.

It should not be interpreted as a guarantee that a prediction is correct.

---

## Future Research Directions

Potential extensions include:

- Convolutional neural networks implemented from scratch.
- Batch normalization.
- Additional weight initialization strategies.
- Learning rate scheduling.
- More extensive hyperparameter optimization.
- Multi-seed statistical evaluation.
- Data augmentation.
- Improved handwriting preprocessing.
- Center-of-mass image alignment.
- External handwritten digit evaluation.
- Multi-digit recognition.
- Out-of-distribution input detection.
- Confidence calibration.
- Model compression.
- Float32 training investigations.
- GPU-based reference benchmarking.
- Interactive digit drawing interface.
- Public application deployment.
- Expanded automated testing.
- Continuous integration.
- Additional independent numerical verification.

These directions represent possible future investigations rather than completed research milestones.

---

## Skills Developed

This project provides practical experience in the following areas.

### Mathematics

- Linear algebra.
- Vector and matrix operations.
- Differential calculus.
- Chain rule.
- Numerical differentiation.
- Probability distributions.
- Mathematical optimization.

### Machine Learning

- Artificial neurons.
- Multilayer neural networks.
- Activation functions.
- Loss functions.
- Backpropagation.
- Gradient-based optimization.
- Multiclass classification.
- Hyperparameter tuning.
- Regularization.
- Early stopping.
- Model evaluation.
- Confidence analysis.

### Scientific Computing

- NumPy.
- Numerical stability.
- Floating-point precision.
- Gradient verification.
- Vectorized computations.
- Computational benchmarking.
- Reproducible experiments.

### Software Engineering

- Modular Python implementation.
- Reusable source code.
- Model checkpointing.
- Input validation.
- Automated testing.
- Error handling.
- Dependency management.
- Application development.
- GitHub version control.

### Research Methodology

- Research question formulation.
- Controlled experimental design.
- Independent verification.
- Dataset provenance.
- Experimental documentation.
- Research integrity.
- Evidence-based interpretation.
- Reproducibility auditing.
- Critical analysis of limitations.

---

## Technologies Used

| Technology | Role |
|---|---|
| Python | Primary programming language |
| NumPy | Mathematical computations and neural network implementation |
| Pandas | Experimental data management |
| Matplotlib | Research visualizations |
| Pillow | Image processing |
| PyTorch | Independent numerical reference |
| Streamlit | Final application interface |
| Google Colab | Research notebook execution |
| Google Drive | Persistent research storage |
| GitHub | Source code and research publication |
| SHA-256 | Artifact fingerprint verification |

---

## References

### Neural Network Foundations

1. Goodfellow, I., Bengio, Y., and Courville, A. (2016). Deep Learning. MIT Press.

   https://www.deeplearningbook.org/

2. Nielsen, M. A. Neural Networks and Deep Learning.

   http://neuralnetworksanddeeplearning.com/

3. Rumelhart, D. E., Hinton, G. E., and Williams, R. J. (1986). Learning representations by back-propagating errors. Nature, 323, 533–536.

   https://doi.org/10.1038/323533a0

### Weight Initialization

4. Glorot, X., and Bengio, Y. (2010). Understanding the difficulty of training deep feedforward neural networks.

   https://proceedings.mlr.press/v9/glorot10a.html

5. He, K., Zhang, X., Ren, S., and Sun, J. (2015). Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification.

   https://arxiv.org/abs/1502.01852

### Optimization

6. Kingma, D. P., and Ba, J. (2015). Adam: A Method for Stochastic Optimization.

   https://arxiv.org/abs/1412.6980

### Regularization

7. Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., and Salakhutdinov, R. (2014). Dropout: A Simple Way to Prevent Neural Networks from Overfitting. Journal of Machine Learning Research, 15, 1929–1958.

   https://jmlr.org/papers/v15/srivastava14a.html

### MNIST

8. LeCun, Y., Bottou, L., Bengio, Y., and Haffner, P. (1998). Gradient-Based Learning Applied to Document Recognition. Proceedings of the IEEE, 86(11), 2278–2324.

   https://doi.org/10.1109/5.726791

### Confidence Calibration

9. Guo, C., Pleiss, G., Sun, Y., and Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks.

   https://proceedings.mlr.press/v70/guo17a.html

### Software Documentation

10. NumPy Documentation.

    https://numpy.org/doc/

11. PyTorch Documentation.

    https://docs.pytorch.org/

12. Streamlit Documentation.

    https://docs.streamlit.io/

13. Python Documentation.

    https://docs.python.org/3/

14. Pillow Documentation.

    https://pillow.readthedocs.io/

---

## Author

**Darma**

Independent AI learner and aspiring artificial intelligence researcher.

### Research Interests

- Artificial intelligence.
- Machine learning.
- Deep learning.
- Neural network mathematics.
- Natural language processing.
- Low-resource language technologies.
- Scientific computing.
- Reproducible AI research.

### Research Portfolio

NeuralNetwork-FromScratch is part of a broader AI learning and research portfolio.

The project complements HausaBridge, a Hausa–English machine translation research project investigating low-resource natural language processing.

Together, these projects explore both the mathematical foundations and practical applications of artificial intelligence.

This project was developed as part of an independent learning programme and preparation for undergraduate artificial intelligence studies.

AI-assisted development and debugging were used during the research workflow. Experimental execution, verification records and documented results provide the evidence supporting the reported findings.

---

## Acknowledgments

This project acknowledges the researchers and open-source communities responsible for the mathematical foundations, benchmark datasets and software tools used throughout the research programme.

Special acknowledgment is given to:

- The MNIST dataset creators.
- The NumPy development community.
- The PyTorch development community.
- The Streamlit development community.
- Researchers contributing to neural network optimization and regularization.
- The broader open-source scientific computing community.

---

## License

See the repository's [LICENSE](LICENSE) file for the applicable licensing terms.

Third-party datasets, software libraries and referenced research materials remain subject to their respective licenses and usage conditions.

---

## Project Status

**Completed — Days 1–10**

The research programme includes:

- Mathematical foundations.
- Artificial neuron implementation.
- Multilayer neural networks.
- Manual backpropagation.
- Optimization algorithms.
- Numerical gradient verification.
- End-to-end neural network training.
- MNIST handwritten digit classification.
- Hyperparameter tuning.
- L2 regularization.
- Inverted dropout.
- Independent PyTorch comparison.
- Classification error analysis.
- Model restoration.
- Historical reproducibility auditing.
- A standalone handwritten digit recognition application.

The final research artifacts preserve the measured results, experimental configurations, verification records and documented limitations.

---

## Final Statement

NeuralNetwork-FromScratch represents a progressive investigation of how neural networks learn, how their mathematical operations can be independently verified and how a trained model can be transformed into a practical artificial intelligence application.

The project emphasizes understanding rather than abstraction, experimental evidence rather than unsupported performance claims, and reproducibility rather than isolated numerical results.

Its principal contribution is an educational, modular and experimentally investigated neural network implementation developed from first principles using NumPy.

---

**NeuralNetwork-FromScratch**

*Understanding artificial intelligence from its mathematical foundations to practical implementation.*

**Researcher: Darma**
