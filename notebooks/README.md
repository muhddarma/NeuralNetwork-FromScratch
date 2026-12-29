
# Research Notebook Documentation

## NeuralNetwork-FromScratch — Days 1–10

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Jupyter](https://img.shields.io/badge/Jupyter-Research%20Notebooks-F37626)
![Google Colab](https://img.shields.io/badge/Google%20Colab-CPU%20Research-F9AB00)
![NumPy](https://img.shields.io/badge/NumPy-From%20Scratch-013243)
![PyTorch](https://img.shields.io/badge/PyTorch-Independent%20Verification-EE4C2C)
![MNIST](https://img.shields.io/badge/Dataset-MNIST-orange)
![Research](https://img.shields.io/badge/Research-10%20Milestones-success)
![Reproducibility](https://img.shields.io/badge/Integrity-SHA256-blue)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

## Overview

This directory contains the ten research notebooks developed throughout the NeuralNetwork-FromScratch project.

The project investigates artificial neural networks from their fundamental mathematical principles to practical implementation, training, optimization, classification, independent numerical verification and application development.

The principal neural network implementation uses Python and NumPy rather than relying on automatic differentiation or high-level deep learning abstractions.

Each notebook represents a progressive research milestone and introduces mathematical or computational capabilities required by subsequent investigations.

The research begins with elementary scalar, vector and matrix operations and concludes with a standalone handwritten digit recognition application supported by verified historical model checkpoints.

The notebooks preserve:

- Mathematical explanations.
- Research objectives.
- Experimental configurations.
- Python implementations.
- Controlled numerical experiments.
- Mathematical verification procedures.
- Numerical gradient checking.
- Manual backpropagation.
- Optimization experiments.
- Model training histories.
- Dataset provenance.
- Classification evaluation.
- Hyperparameter comparisons.
- Regularization experiments.
- Independent PyTorch comparisons.
- Computational performance measurements.
- Research visualizations.
- Reusable source module exports.
- Model checkpoint exports.
- Research findings.
- Research limitations.
- Artifact integrity manifests.
- Historical reproducibility procedures.

The notebooks are intended to provide a transparent record of the research process rather than simply presenting final classification results.

---

## Table of Contents

- [Notebook Directory Structure](#notebook-directory-structure)
- [Research Roadmap](#research-roadmap)
- [Research Objectives](#research-objectives)
- [Research Methodology](#research-methodology)
- [Research Environment](#research-environment)
- [Notebook Execution Order](#notebook-execution-order)
- [Historical Dependencies](#historical-dependencies)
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
- [Source Module Development](#source-module-development)
- [Dataset Reproducibility](#dataset-reproducibility)
- [Model Checkpoint Preservation](#model-checkpoint-preservation)
- [Research Artifact Organization](#research-artifact-organization)
- [Notebook Execution Instructions](#notebook-execution-instructions)
- [Interrupted Execution Recovery](#interrupted-execution-recovery)
- [Research Integrity Verification](#research-integrity-verification)
- [GitHub Publication Workflow](#github-publication-workflow)
- [Troubleshooting](#troubleshooting)
- [Research Findings](#research-findings)
- [Research Limitations](#research-limitations)
- [Future Research](#future-research)
- [References](#references)
- [Author](#author)

---

## Notebook Directory Structure

    notebooks/
    |
    |-- 01_mathematical_foundations_and_artificial_neurons.ipynb
    |
    |-- 02_activation_functions_and_forward_propagation.ipynb
    |
    |-- 03_loss_functions_and_numerical_gradient_checking.ipynb
    |
    |-- 04_backpropagation_from_first_principles.ipynb
    |
    |-- 05_gradient_descent_and_optimization_algorithms.ipynb
    |
    |-- 06_complete_trainable_multilayer_neural_network.ipynb
    |
    |-- 07_mnist_handwritten_digit_classification.ipynb
    |
    |-- 08_hyperparameter_tuning_and_regularization.ipynb
    |
    |-- 09_pytorch_comparison_and_error_analysis.ipynb
    |
    |-- 10_final_reproducibility_audit_and_application.ipynb
    |
    `-- README.md

The numerical prefixes identify the intended research execution order.

The original notebooks and their corresponding experimental archives remain the authoritative records of executed research.

---

## Research Roadmap

| Day | Research Milestone | Principal Investigation | Status |
|---|---|---|---|
| 1 | Mathematical Foundations | Artificial neurons and perceptrons | Completed |
| 2 | Activation Functions | Nonlinear transformations and forward propagation | Completed |
| 3 | Loss Functions | Objective functions and numerical gradients | Completed |
| 4 | Backpropagation | Manual analytical gradient propagation | Completed |
| 5 | Optimization | Gradient-based parameter updates | Completed |
| 6 | Complete Neural Network | End-to-end training and checkpointing | Completed |
| 7 | MNIST Classification | Full-dataset handwritten digit recognition | Completed |
| 8 | Hyperparameter Tuning | Architecture, optimization and regularization | Completed |
| 9 | PyTorch Comparison | Independent numerical verification | Completed |
| 10 | Final Audit and Application | Historical reproducibility and practical inference | Completed |

### Research Progression

    Day 1
    Mathematical foundations
            |
            v
    Day 2
    Activation functions and forward propagation
            |
            v
    Day 3
    Loss functions and numerical gradients
            |
            v
    Day 4
    Manual backpropagation
            |
            v
    Day 5
    Gradient-based optimization
            |
            v
    Day 6
    Complete trainable neural network
            |
            v
    Day 7
    MNIST handwritten digit classification
            |
            v
    Day 8
    Hyperparameter tuning and regularization
            |
            v
    Day 9
    Independent PyTorch verification
            |
            v
    Day 10
    Historical reproducibility and application

---

## Research Objectives

The research programme investigates the following objectives:

1. Understand the mathematics underlying artificial neural networks.
2. Implement artificial neurons directly using NumPy.
3. Investigate perceptron classification.
4. Implement nonlinear activation functions.
5. Construct fully connected neural network layers.
6. Implement multilayer forward propagation.
7. Investigate neural network loss functions.
8. Derive analytical loss gradients.
9. Implement numerical gradient checking.
10. Implement manual backpropagation.
11. Investigate gradient-based optimization algorithms.
12. Implement gradient clipping.
13. Construct a reusable training pipeline.
14. Implement early stopping.
15. Implement persistent model checkpointing.
16. Investigate nonlinear synthetic classification.
17. Train a neural network on MNIST.
18. Evaluate multiclass classification performance.
19. Investigate hyperparameter sensitivity.
20. Implement L2 regularization.
21. Implement inverted dropout.
22. Compare NumPy computations against PyTorch.
23. Investigate classification error patterns.
24. Benchmark computational performance.
25. Verify historical model restoration.
26. Preserve reproducible experimental evidence.
27. Develop a standalone handwritten digit recognition application.

---

## Research Methodology

### Progressive Research Design

Each notebook introduces a defined research question and builds upon previously established mathematical or computational components.

The general research workflow is:

    Define research question
              |
              v
    Establish mathematical formulation
              |
              v
    Implement computational operations
              |
              v
    Conduct controlled experiments
              |
              v
    Verify numerical behaviour
              |
              v
    Evaluate experimental results
              |
              v
    Generate research visualizations
              |
              v
    Document findings and limitations
              |
              v
    Export reusable research artifacts
              |
              v
    Verify artifact integrity
              |
              v
    Publish research evidence

### Notebook Organization

Depending on the research milestone, notebooks contain sections addressing:

| Section | Purpose |
|---|---|
| Research introduction | Establish research context |
| Research objectives | Define the investigation |
| Environment preparation | Configure dependencies and runtime |
| Historical recovery | Recover previous research artifacts |
| Experimental configuration | Establish controlled conditions |
| Mathematical formulation | Explain the relevant equations |
| Implementation | Construct computational components |
| Verification | Investigate numerical correctness |
| Experiment execution | Generate measured results |
| Evaluation | Interpret experimental behaviour |
| Visualization | Present research evidence |
| Source export | Preserve reusable Python modules |
| Model export | Preserve model parameters and checkpoints |
| Research findings | Document supported conclusions |
| Research limitations | Establish the scope of findings |
| Integrity audit | Verify required research outputs |
| Artifact manifest | Preserve file fingerprints |
| Archive generation | Package research evidence |
| Research conclusion | Summarize the milestone |

Earlier notebooks may use simpler structures than the later research milestones.

### Experimental Controls

Depending on the experiment, controlled conditions include:

- Fixed random seeds.
- Identical initial parameters.
- Preserved dataset partitions.
- Controlled training subsets.
- Consistent numerical precision.
- Deterministic batch ordering.
- Documented learning rates.
- Documented optimizer settings.
- Equivalent model architectures.
- Consistent evaluation metrics.

Intentional differences between experimental conditions are documented.

### Research Transparency

The project preserves measured experimental outputs.

Verification criteria should not be modified merely to force unsuccessful experiments to pass.

Unexpected results and unsuccessful configurations remain relevant research evidence.

---

## Research Environment

### Principal Execution Platform

The original research workflow uses Google Colab.

Persistent Google Drive storage is used to preserve research archives, model checkpoints and historical experimental artifacts.

The principal research experiments are designed for CPU execution.

### Software Environment

| Component | Purpose |
|---|---|
| Python | Programming language |
| NumPy | Mathematical and neural network computations |
| Pandas | Structured experimental records |
| Matplotlib | Research visualizations |
| Pillow | Image processing and figure verification |
| PyTorch | Independent numerical reference |
| Streamlit | Final application interface |
| Tabulate | Structured notebook reporting |
| Threadpoolctl | Numerical thread configuration |
| Jupyter | Interactive notebook execution |
| Google Colab | Cloud notebook execution |
| Google Drive | Persistent research storage |
| GitHub | Research publication |

### Python Standard Library Components

The notebooks additionally use standard library modules where appropriate, including:

- pathlib
- json
- hashlib
- zipfile
- time
- math
- sys
- os
- shutil
- subprocess
- importlib
- platform
- io

### Numerical Precision

Float64 precision is used in the principal MNIST experiments and controlled independent numerical comparisons.

Day 9 additionally investigates Float32 inference.

### Dependency Versions

Execution-specific dependency versions are preserved in the corresponding environment inventory artifacts.

For historical reproduction, consult the notebook-specific installation instructions and recorded package versions.

Installing the latest available package versions does not necessarily reproduce the original environment.

### Hardware Requirements

| Resource | Requirement |
|---|---|
| CPU | Required |
| GPU | Not required |
| RAM | Sufficient for MNIST arrays and training computations |
| Persistent storage | Required for historical archive recovery |
| Internet access | Required for initial package and dataset acquisition |

The project does not require a dedicated GPU.

Training duration depends on the available CPU, numerical libraries, memory and runtime configuration.

---

## Notebook Execution Order

Execute the notebooks in the following order when reproducing the complete research programme.

| Order | Notebook | Principal Output |
|---:|---|---|
| 1 | [Day 1 Notebook](01_mathematical_foundations_and_artificial_neurons.ipynb) | Mathematical and artificial neuron foundations |
| 2 | [Day 2 Notebook](02_activation_functions_and_forward_propagation.ipynb) | Forward propagation components |
| 3 | [Day 3 Notebook](03_loss_functions_and_numerical_gradient_checking.ipynb) | Loss functions and gradient verification |
| 4 | [Day 4 Notebook](04_backpropagation_from_first_principles.ipynb) | Manual backpropagation |
| 5 | [Day 5 Notebook](05_gradient_descent_and_optimization_algorithms.ipynb) | Optimization and gradient clipping |
| 6 | [Day 6 Notebook](06_complete_trainable_multilayer_neural_network.ipynb) | Complete training and checkpointing |
| 7 | [Day 7 Notebook](07_mnist_handwritten_digit_classification.ipynb) | Trained MNIST classification model |
| 8 | [Day 8 Notebook](08_hyperparameter_tuning_and_regularization.ipynb) | Validation-selected regularization-capable model |
| 9 | [Day 9 Notebook](09_pytorch_comparison_and_error_analysis.ipynb) | Independent framework comparison |
| 10 | [Day 10 Notebook](10_final_reproducibility_audit_and_application.ipynb) | Verified standalone application |

### Execution Principles

- Execute cells in their intended order.
- Complete dependency installation before importing libraries.
- Initialize persistent storage before recovering historical artifacts.
- Preserve experimental configurations.
- Verify historical archives before using recovered source files.
- Preserve original dataset fingerprints.
- Avoid generating replacement dataset partitions during historical reproduction.
- Investigate failed verification checks.
- Preserve generated research archives.
- Retain the original notebook outputs where appropriate.

Later notebooks depend on artifacts generated during earlier research milestones.

Executing an isolated later notebook may require recovering its historical dependencies first.

---

## Historical Dependencies

### Conceptual Dependency Structure

    Days 1–4
    Mathematical and neural network foundations
                    |
                    v
    Day 5
    Optimizers and gradient clipping
                    |
                    v
    Day 6
    Training and checkpointing
                    |
                    v
    Day 7
    MNIST dataset and trained model
                    |
                    v
    Day 8
    Regularization and selected model
                    |
                    v
    Day 9
    Independent reference implementation
                    |
                    v
    Day 10
    Final source recovery and application

### Principal Historical Dependencies

| Notebook | Historical Requirements |
|---|---|
| Day 1 | Initial research environment |
| Day 2 | Mathematical foundations |
| Day 3 | Activation and forward propagation concepts |
| Day 4 | Loss functions and numerical gradient verification |
| Day 5 | Previously developed neural network components |
| Day 6 | Day 5 source modules and research archive |
| Day 7 | Complete training and checkpointing infrastructure |
| Day 8 | Day 7 dataset, split manifest, source modules and benchmark |
| Day 9 | Day 8 source modules and controlled training subset |
| Day 10 | Essential Day 7, Day 8 and Day 9 historical archives |

This table summarizes the principal dependencies rather than every individual file referenced by each notebook.

The original notebook recovery cells define the exact archive and artifact requirements.

### Persistent Storage Structure

The original research storage follows a structure resembling:

    MyDrive/
    |
    `-- NeuralNetwork-FromScratch/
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
            |
            `-- MNIST/
                `-- mnist.npz

Individual research directories may contain:

- Exported research archives.
- Experiment completion records.
- Persistent training checkpoints.
- Source module exports.
- Research configurations.
- Dataset provenance records.

The exact paths are defined by the corresponding notebook configuration.

### Historical Archive Preservation

Historical research archives should not be overwritten unnecessarily.

Preserving the original archives supports:

- Historical source recovery.
- Dataset identity verification.
- Model restoration.
- Experiment reproduction.
- Artifact fingerprint comparison.
- Final historical auditing.

---

## Day 1 — Mathematical Foundations

### Notebook

[01_mathematical_foundations_and_artificial_neurons.ipynb](01_mathematical_foundations_and_artificial_neurons.ipynb)

### Research Title

Mathematical Foundations and Artificial Neurons

### Research Question

How can the fundamental computations of artificial neurons be represented using elementary mathematics and NumPy?

### Research Objectives

- Understand scalar arithmetic.
- Investigate vector operations.
- Investigate matrix operations.
- Understand dot products.
- Calculate weighted sums.
- Investigate bias terms.
- Implement artificial neuron computations.
- Investigate perceptron classification.
- Establish mathematical foundations for neural network development.

### Artificial Neuron

An artificial neuron computes:

$$
z=\sum_{i=1}^{n}w_ix_i+b
$$

The activation output is:

$$
a=f(z)
$$

Where:

- x represents input features.
- w represents trainable weights.
- b represents the bias.
- z represents the weighted input.
- a represents the neuron output.

### Vector Representation

The weighted input can be expressed as:

$$
z=w^Tx+b
$$

This formulation connects elementary neuron computations with linear algebra.

### Perceptron Classification

A classical threshold-based perceptron predicts:

$$
\hat{y}=
\begin{cases}
1 & z\geq0\\
0 & z<0
\end{cases}
$$

### Experimental Methodology

Controlled numerical examples investigate:

- Input feature contributions.
- Weight effects.
- Bias effects.
- Weighted input calculations.
- Elementary classification behaviour.
- Mathematical consistency.

### Verification Scope

The notebook investigates agreement between manually calculated reference values and NumPy computations.

### Principal Research Outputs

- Mathematical calculations.
- Artificial neuron examples.
- Perceptron investigations.
- Numerical verification records.
- Supporting research visualizations.
- Preserved experimental parameters.

### Research Significance

Day 1 establishes the mathematical foundation required for subsequent neural network development.

The milestone does not establish large-scale predictive performance.

### Research Evidence

[Day 1 Experimental Artifacts](../experiments/mathematical_foundations/)

---

## Day 2 — Activation Functions and Forward Propagation

### Notebook

[02_activation_functions_and_forward_propagation.ipynb](02_activation_functions_and_forward_propagation.ipynb)

### Research Title

Activation Functions and Forward Propagation

### Research Question

How do nonlinear activation functions and multilayer transformations allow neural networks to represent complex relationships?

### Research Objectives

- Implement nonlinear activation functions.
- Investigate activation ranges.
- Investigate numerical stability.
- Implement parameter initialization.
- Construct fully connected layers.
- Implement multilayer forward propagation.
- Verify input and output dimensions.
- Investigate intermediate neural network representations.

### Dense Layer Computation

$$
Z=XW+b
$$

$$
A=f(Z)
$$

### Sigmoid Activation

$$
\sigma(z)=\frac{1}{1+e^{-z}}
$$

### Hyperbolic Tangent

$$
f(z)=\tanh(z)
$$

### ReLU Activation

$$
f(z)=\max(0,z)
$$

### Softmax Activation

$$
p_i=
\frac{e^{z_i}}
{\sum_{j=1}^{K}e^{z_j}}
$$

A numerically stable implementation subtracts the maximum logit before exponentiation.

### Multilayer Forward Propagation

For layer l:

$$
Z^{[l]}=A^{[l-1]}W^{[l]}+b^{[l]}
$$

$$
A^{[l]}=f^{[l]}(Z^{[l]})
$$

### Experimental Investigations

| Investigation | Purpose |
|---|---|
| Activation functions | Investigate nonlinear transformations |
| Activation curves | Examine response characteristics |
| Parameter initialization | Establish initial network states |
| Dense layers | Implement parameterized transformations |
| Forward propagation | Calculate multilayer outputs |
| Shape verification | Confirm dimensional consistency |
| Softmax normalization | Verify probability structure |

### Relevant Source Modules

- [activations.py](../src/activations.py)
- [initialization.py](../src/initialization.py)
- [dense.py](../src/dense.py)
- [network.py](../src/network.py)

### Principal Research Outputs

- Activation function investigations.
- Numerical verification records.
- Forward propagation examples.
- Parameter initialization records.
- Network architecture investigations.
- Supporting visualizations.
- Reusable source implementations.

### Research Significance

Day 2 introduces the reusable forward computational architecture required by subsequent neural network training.

### Research Evidence

[Day 2 Experimental Artifacts](../experiments/activation_functions_and_forward_propagation/)

---

## Day 3 — Loss Functions and Gradient Checking

### Notebook

[03_loss_functions_and_numerical_gradient_checking.ipynb](03_loss_functions_and_numerical_gradient_checking.ipynb)

### Research Title

Loss Functions and Numerical Gradient Checking

### Research Question

How can neural network prediction errors be quantified, and how can analytical derivatives be independently investigated?

### Research Objectives

- Implement neural network loss functions.
- Investigate loss function behaviour.
- Calculate analytical loss gradients.
- Investigate numerical stability.
- Implement finite-difference gradient approximation.
- Compare analytical and numerical derivatives.
- Quantify numerical gradient errors.

### Mean Squared Error

$$
L=
\frac{1}{N}
\sum_{i=1}^{N}
(y_i-\hat{y}_i)^2
$$

### Binary Cross-Entropy

$$
L=
-\frac{1}{N}
\sum_{i=1}^{N}
[y_i\log(p_i)+(1-y_i)\log(1-p_i)]
$$

### Categorical Cross-Entropy

$$
L=
-\frac{1}{N}
\sum_{i=1}^{N}
\sum_{j=1}^{K}
y_{ij}\log(p_{ij})
$$

### Central Finite-Difference Approximation

$$
g_{\text{numerical}}
=
\frac{
L(\theta+\epsilon)-L(\theta-\epsilon)
}{
2\epsilon
}
$$

### Absolute Gradient Error

$$
E_{\text{absolute}}
=
|g_{\text{analytical}}-g_{\text{numerical}}|
$$

### Relative Gradient Error

One possible relative error formulation is:

$$
E_{\text{relative}}
=
\frac{
|g_{\text{analytical}}-g_{\text{numerical}}|
}{
|g_{\text{analytical}}|+
|g_{\text{numerical}}|+\epsilon
}
$$

### Experimental Methodology

Controlled predictions and target values are used to evaluate the loss functions.

Numerical parameter perturbations provide approximate reference derivatives.

The analytical and numerical gradients are compared using documented verification tolerances.

### Relevant Source Modules

- [losses.py](../src/losses.py)
- [gradient_check.py](../src/gradient_check.py)

### Principal Research Outputs

- Loss function calculations.
- Analytical gradient records.
- Numerical gradient records.
- Absolute and relative error measurements.
- Numerical stability investigations.
- Research visualizations.
- Reusable loss and gradient verification implementations.

### Research Significance

Day 3 establishes the mathematical objectives and numerical verification procedures required for manual backpropagation.

### Research Evidence

[Day 3 Experimental Artifacts](../experiments/loss_functions_and_gradient_checking/)

---

## Day 4 — Backpropagation

### Notebook

[04_backpropagation_from_first_principles.ipynb](04_backpropagation_from_first_principles.ipynb)

### Research Title

Backpropagation from First Principles

### Research Question

How can gradients be propagated backward through multilayer neural networks without automatic differentiation?

### Research Objectives

- Understand the chain rule.
- Implement activation derivatives.
- Calculate weight gradients.
- Calculate bias gradients.
- Propagate gradients between layers.
- Implement complete manual backpropagation.
- Verify analytical gradients numerically.
- Investigate gradient dimensions and magnitudes.

### Forward Computation

$$
Z^{[l]}=
A^{[l-1]}W^{[l]}+b^{[l]}
$$

$$
A^{[l]}=f(Z^{[l]})
$$

### Activation Backward Computation

$$
dZ^{[l]}=
dA^{[l]}\odot f'(Z^{[l]})
$$

### Weight Gradient

$$
dW^{[l]}=
(A^{[l-1]})^TdZ^{[l]}
$$

### Bias Gradient

$$
db^{[l]}=
\sum_i dZ_i^{[l]}
$$

### Input Gradient

$$
dA^{[l-1]}=
dZ^{[l]}(W^{[l]})^T
$$

Batch averaging is applied consistently according to the loss-gradient convention.

### Softmax and Cross-Entropy Gradient

For a batch-averaged categorical cross-entropy objective:

$$
\frac{\partial L}{\partial Z}
=
\frac{P-Y}{N}
$$

The implementation must avoid applying batch averaging twice.

### Experimental Methodology

Controlled multilayer neural networks are evaluated using known inputs and target values.

Forward propagation produces predictions and intermediate representations.

Manual backpropagation calculates analytical parameter gradients.

Numerical gradient checking independently investigates gradient correctness.

### Relevant Source Modules

- [activation_backward.py](../src/activation_backward.py)
- [dense.py](../src/dense.py)
- [network.py](../src/network.py)
- [gradient_check.py](../src/gradient_check.py)

### Principal Research Outputs

- Analytical parameter gradients.
- Numerical gradient comparisons.
- Layer-wise gradient investigations.
- Gradient dimension verification.
- Research visualizations.
- Updated neural network source implementations.

### Research Significance

Day 4 establishes the learning mechanism through which neural networks calculate parameter update signals.

The principal implementation performs this process explicitly rather than relying on automatic differentiation.

### Research Evidence

[Day 4 Experimental Artifacts](../experiments/backpropagation_from_first_principles/)

---

## Day 5 — Optimization Algorithms

### Notebook

[05_gradient_descent_and_optimization_algorithms.ipynb](05_gradient_descent_and_optimization_algorithms.ipynb)

### Research Title

Gradient Descent and Optimization Algorithms

### Research Question

How do gradient-based optimization algorithms influence parameter updates and neural network convergence?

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

### Momentum

A common momentum formulation is:

$$
v_t=\beta v_{t-1}+g_t
$$

$$
\theta_{t+1}
=
\theta_t-\eta v_t
$$

The exact momentum scaling convention is defined by the source implementation.

### Adam Optimization

First-moment estimate:

$$
m_t=
\beta_1m_{t-1}+(1-\beta_1)g_t
$$

Second-moment estimate:

$$
v_t=
\beta_2v_{t-1}+(1-\beta_2)g_t^2
$$

Bias correction:

$$
\hat{m}_t=
\frac{m_t}{1-\beta_1^t}
$$

$$
\hat{v}_t=
\frac{v_t}{1-\beta_2^t}
$$

Parameter update:

$$
\theta_t=
\theta_{t-1}
-\eta
\frac{\hat{m}_t}
{\sqrt{\hat{v}_t}+\epsilon}
$$

### Gradient Clipping

The global gradient norm is:

$$
\|g\|_2=
\sqrt{\sum_i g_i^2}
$$

When the norm exceeds the clipping threshold c:

$$
g_{\text{clipped}}
=
g\frac{c}{\|g\|_2}
$$

### Experimental Investigations

- Controlled optimizer equation verification.
- Sequential parameter updates.
- Learning rate sensitivity.
- Optimization convergence.
- Gradient magnitude investigation.
- Gradient clipping.
- Trained model preservation.
- Model restoration consistency.

### Relevant Source Modules

- [optimizers.py](../src/optimizers.py)
- [gradient_clipping.py](../src/gradient_clipping.py)

### Reported Completion Results

| Component | Count |
|---|---:|
| Reusable source modules | 9 |
| Trained experimental models | 6 |
| Passed integrity checks | 29 |
| Verified artifact hashes | 56 |

### Principal Research Evidence

[Optimizer Equation Verification](../experiments/gradient_descent_and_optimization/optimizer_equation_verification.csv)

[Day 5 Experimental Artifacts](../experiments/gradient_descent_and_optimization/)

### Research Significance

Day 5 enables the previously implemented neural network to update its trainable parameters.

The milestone establishes the optimization infrastructure required for complete neural network training.

Optimizer comparisons are specific to the tested experimental conditions.

---

## Day 6 — Complete Trainable Neural Network

### Notebook

[06_complete_trainable_multilayer_neural_network.ipynb](06_complete_trainable_multilayer_neural_network.ipynb)

### Research Title

Complete Trainable Multilayer Neural Network

### Research Question

Can the independently implemented neural network learn nonlinear classification relationships using a complete reusable training pipeline?

### Research Objectives

- Recover historical source modules.
- Construct a complete trainable neural network.
- Generate a synthetic nonlinear classification dataset.
- Establish independent experimental partitions.
- Implement mini-batch training.
- Implement early stopping.
- Implement persistent checkpointing.
- Restore the selected model.
- Verify controlled training reproducibility.
- Evaluate classification performance.
- Verify standalone source execution.

### Synthetic Dataset

The experiment uses a synthetic classification problem inspired by XOR.

| Partition | Samples |
|---|---:|
| Training | 600 |
| Validation | 150 |
| Test | 150 |
| Total | 900 |

### Dataset File

[synthetic_xor_day06.csv](../data/synthetic_xor_day06.csv)

### Training Pipeline

    Initialize neural network
               |
               v
    Select training mini-batch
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
    Checkpoint selection
               |
               v
    Early stopping
               |
               v
    Restore selected model
               |
               v
    Final test evaluation

### Early Stopping

Early stopping monitors validation performance.

Training may terminate when validation loss fails to improve sufficiently over the configured patience interval.

The exact stopping convention is defined by the original implementation.

### Checkpointing

Persistent checkpoints preserve model parameters and relevant training state.

The selected checkpoint is restored before final test evaluation.

### Experimental Verification

| Verification | Scope |
|---|---|
| Historical archive recovery | Day 5 |
| Historical source modules | 9 |
| Training dataset | 600 samples |
| Validation dataset | 150 samples |
| Test dataset | 150 samples |
| Dataset independence | Partition separation |
| Early stopping | Unit verification |
| Checkpointing | Unit verification |
| Training reproducibility | Controlled repeated execution |
| Standalone execution | Fresh Python process |
| Final source modules | 11 |
| Research figures | 5 |
| Final integrity audit | 23 checks |

### Relevant Source Modules

- [training.py](../src/training.py)
- [checkpointing.py](../src/checkpointing.py)

### Principal Research Outputs

- Synthetic classification dataset.
- Training and validation histories.
- Early stopping verification.
- Checkpoint verification.
- Model restoration records.
- Classification evaluation.
- Decision boundary investigation.
- Five research figures.
- Reusable training and checkpointing implementations.

### Preserved Model

[day06_best_model_checkpoint.json](../models/day06_best_model_checkpoint.json)

### Research Evidence

[Day 6 Final Integrity Audit](../experiments/complete_trainable_neural_network/day06_final_integrity_audit.csv)

[Day 6 Experimental Artifacts](../experiments/complete_trainable_neural_network/)

### Research Significance

Day 6 integrates the mathematical and optimization components into a reusable end-to-end neural network training system.

Synthetic nonlinear classification provides a controlled investigation of learning behaviour.

It does not establish equivalent performance on naturally occurring datasets.

---

## Day 7 — MNIST Classification

### Notebook

[07_mnist_handwritten_digit_classification.ipynb](07_mnist_handwritten_digit_classification.ipynb)

### Research Title

MNIST Handwritten Digit Classification

### Research Question

Can a fully connected neural network implemented directly using NumPy learn to classify handwritten digits from the MNIST benchmark?

### Research Objectives

- Acquire and verify the MNIST dataset.
- Preserve dataset provenance.
- Establish reproducible experimental partitions.
- Investigate class distributions.
- Normalize grayscale image features.
- Investigate exact image overlap.
- Train a multiclass neural network.
- Apply Adam optimization.
- Monitor validation performance.
- Preserve persistent checkpoints.
- Restore the selected model.
- Evaluate the official test partition.
- Investigate classification errors.
- Implement individual digit inference.

### MNIST Dataset Configuration

| Property | Value |
|---|---|
| Official training samples | 60,000 |
| Experimental training samples | 55,000 |
| Validation samples | 5,000 |
| Official test samples | 10,000 |
| Total samples | 70,000 |
| Image dimensions | 28 × 28 |
| Image channels | 1 |
| Input features | 784 |
| Output classes | 10 |
| Principal numerical precision | Float64 |

### Dataset Source

https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz

### Dataset Preprocessing

Each image is flattened into a vector containing 784 features.

Pixel values are normalized using:

$$
x_{\text{normalized}}
=
\frac{x}{255}
$$

The resulting feature values lie between zero and one.

### Neural Network Architecture

    Input: 784 features
             |
             v
    Dense: 128 neurons
    ReLU
             |
             v
    Dense: 64 neurons
    ReLU
             |
             v
    Dense: 10 neurons
             |
             v
    Softmax probabilities

### Parameter Accounting

| Layer | Parameters |
|---|---:|
| Input to hidden layer 1 | 100,480 |
| Hidden layer 1 to hidden layer 2 | 8,256 |
| Hidden layer 2 to output | 650 |
| Total | 109,386 |

### Evaluation Metrics

- Training loss.
- Validation loss.
- Training accuracy.
- Validation accuracy.
- Test cross-entropy.
- Test accuracy.
- Per-class precision.
- Per-class recall.
- Per-class F1.
- Macro F1.
- Weighted F1.
- Confusion matrix.
- Prediction confidence.
- Classification errors.

### Research Visualizations

#### MNIST Samples

![MNIST Samples](../figures/day07_mnist_sample_images.png)

#### Dataset Class Distribution

![MNIST Class Distribution](../figures/day07_mnist_class_distribution.png)

#### Training Convergence

![Training and Validation Loss](../figures/day07_training_validation_loss.png)

#### Classification Performance

![MNIST Confusion Matrix](../figures/day07_test_confusion_matrix.png)

#### Classification Error Examples

![Misclassified Digits](../figures/day07_misclassified_digit_examples.png)

### Relevant Source Modules

- [evaluation.py](../src/evaluation.py)
- [mnist_inference.py](../src/mnist_inference.py)

### Principal Research Outputs

- Original MNIST dataset provenance.
- Dataset split manifest.
- Dataset inventory.
- Class distribution records.
- Preprocessing verification.
- Exact image overlap investigation.
- Training histories.
- Selected model checkpoint.
- Final benchmark metrics.
- Individual test predictions.
- Classification error analysis.
- Research visualizations.

### Reported Completion Results

| Component | Count |
|---|---:|
| Training samples | 55,000 |
| Validation samples | 5,000 |
| Official test samples | 10,000 |
| Trainable parameters | 109,386 |
| Reusable source modules | 13 |
| Passed integrity checks | 41 |
| Verified artifact hashes | 63 |

### Preserved Model

[day07_mnist_best_checkpoint.json](../models/day07_mnist_best_checkpoint.json)

### Research Evidence

- [Dataset Provenance](../data/mnist/day07_dataset_provenance.json)
- [Dataset Split Manifest](../data/mnist/day07_mnist_split_manifest.csv)
- [Final Test Metrics](../experiments/mnist_handwritten_digit_classification/day07_final_test_metrics.csv)
- [Day 7 Experimental Artifacts](../experiments/mnist_handwritten_digit_classification/)

### Research Significance

Day 7 establishes the principal full-dataset MNIST benchmark for the independently implemented NumPy neural network.

---

## Day 8 — Hyperparameter Tuning and Regularization

### Notebook

[08_hyperparameter_tuning_and_regularization.ipynb](08_hyperparameter_tuning_and_regularization.ipynb)

### Research Title

Hyperparameter Tuning and Regularization

### Research Question

How do learning rate, batch size, network architecture, L2 regularization and dropout influence neural network performance and generalization?

### Research Objectives

- Recover the verified Day 7 dataset.
- Preserve historical dataset partitions.
- Construct a balanced tuning subset.
- Investigate learning rate sensitivity.
- Investigate mini-batch size.
- Compare network architectures.
- Implement L2 regularization.
- Implement inverted dropout.
- Verify regularized gradients.
- Investigate generalization gaps.
- Rank configurations using validation loss.
- Train the selected configuration on the full training partition.
- Compare historical benchmark performance.

### Experimental Configuration

| Property | Value |
|---|---|
| Tuning training samples | 10,000 |
| Samples per digit | 1,000 |
| Validation samples | 5,000 |
| Full training samples | 55,000 |
| Official test samples | 10,000 |
| Hyperparameter configurations | 12 |
| Tuning epochs per configuration | 5 |
| Tuning epoch records | 60 |
| Final maximum training epochs | 15 |
| Early stopping patience | 4 |
| Optimizer | Adam |
| Principal random seed | 42 |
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

### Hyperparameter Experiments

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

The exported configuration artifact remains the authoritative record of the executed experiments.

### Architecture Parameter Comparison

| Architecture | Trainable Parameters |
|---|---:|
| 784–128–64–10 | 109,386 |
| 784–64–32–10 | 52,650 |
| 784–128–10 | 101,770 |

### L2 Regularization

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
\nabla_WL_{\text{data}}
+
\lambda W
$$

### Inverted Dropout

During training:

$$
\tilde{a}
=
\frac{m\odot a}{1-p}
$$

Dropout is disabled during validation and inference.

### Generalization Gap

$$
G=
A_{\text{training}}
-
A_{\text{validation}}
$$

A smaller generalization gap does not necessarily establish superior predictive performance.

### Model Selection

The twelve configurations are ranked using validation loss.

The selected configuration is subsequently trained using the complete historical 55,000-image training partition.

The official test partition is excluded from direct hyperparameter ranking.

### Research Visualizations

#### Hyperparameter Ranking

![Hyperparameter Ranking](../figures/day08_hyperparameter_ranking.png)

#### Learning Rate Sensitivity

![Learning Rate Sensitivity](../figures/day08_learning_rate_sensitivity.png)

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

### Principal Research Outputs

- Historical dataset recovery records.
- Balanced tuning subset manifest.
- L2 unit verification.
- Dropout unit verification.
- Numerical gradient verification.
- Regularized checkpoint verification.
- Twelve hyperparameter configurations.
- Sixty tuning epoch records.
- Validation-based configuration ranking.
- Selected hyperparameter configuration.
- Full-dataset training history.
- Final benchmark metrics.
- Historical benchmark comparison.
- Research findings and limitations.

### Notebook Output Inventory

| Component | Count |
|---|---:|
| Hyperparameter configurations | 12 |
| Tuning epoch records | 60 |
| Research CSV files | 32 |
| Research figures | 12 |
| Reusable source modules | 16 |
| Final integrity checks | 39 |
| Artifact hashes | 66 |
| Complete archive files | 67 |

The executed manifest provides the authoritative exported inventory.

### Preserved Model

[day08_selected_model_checkpoint.json](../models/day08_selected_model_checkpoint.json)

### Research Evidence

- [Tuning Subset Manifest](../data/mnist/day08_tuning_subset_manifest.csv)
- [Hyperparameter Configurations](../experiments/hyperparameter_tuning_and_regularization/day08_hyperparameter_configurations.csv)
- [Hyperparameter Results](../experiments/hyperparameter_tuning_and_regularization/day08_hyperparameter_results.csv)
- [Selected Hyperparameters](../experiments/hyperparameter_tuning_and_regularization/day08_selected_hyperparameters.json)
- [Final Test Metrics](../experiments/hyperparameter_tuning_and_regularization/day08_final_test_metrics.csv)
- [Day 8 Experimental Artifacts](../experiments/hyperparameter_tuning_and_regularization/)

### Research Significance

Day 8 introduces controlled hyperparameter investigation and regularization.

The research does not assume that stronger regularization or larger networks necessarily produce better validation performance.

---

## Day 9 — PyTorch Comparison and Error Analysis

### Notebook

[09_pytorch_comparison_and_error_analysis.ipynb](09_pytorch_comparison_and_error_analysis.ipynb)

### Research Title

Independent PyTorch Comparison and Error Analysis

### Research Question

Do the independently implemented NumPy neural network computations agree with an established deep learning framework under equivalent experimental conditions?

### Research Objectives

- Recover verified historical source modules.
- Recover the original MNIST dataset.
- Preserve the historical experimental partitions.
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
- Investigate prediction agreement.
- Investigate classification errors.
- Compare numerical precision.
- Benchmark computational performance.
- Verify model restoration.

### Controlled Experimental Configuration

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
| Dropout during paired training | Disabled | Disabled |
| L2 during paired training | Disabled | Disabled |
| Numerical precision | Float64 | Float64 |
| Device | CPU | CPU |

### Parameter Transfer

NumPy and PyTorch use different dense-layer weight matrix orientations.

Equivalent parameter transfer requires:

$$
W_{\text{PyTorch}}
=
W_{\text{NumPy}}^T
$$

### Numerical Verification

The principal comparison criterion is:

$$
|a-b|
\leq
\text{atol}
+
\text{rtol}|b|
$$

| Tolerance | Value |
|---|---:|
| Absolute tolerance | 1e-9 |
| Relative tolerance | 1e-7 |

Operation-specific tolerances are documented separately where required.

### Independent Verification Scope

| Investigation | Verification Method |
|---|---|
| Initial parameters | Exact parameter comparison |
| Forward propagation | Logit and probability comparison |
| Cross-entropy | Equivalent objective comparison |
| Backpropagation | Manual gradients versus autograd |
| L2 regularization | Penalty and gradient comparison |
| Dropout | Identical fixed-mask comparison |
| Adam | Sequential parameter update comparison |
| Gradient clipping | Global norm clipping comparison |
| Training | Controlled paired trajectories |
| Classification | Prediction and metric comparison |

### Randomized Gradient Verification

The research includes eighty randomized parameter-gradient comparisons.

These experiments investigate numerical agreement across controlled generated inputs and targets.

### Adam Verification

Twenty controlled Adam parameter update comparisons investigate agreement between the custom optimizer and PyTorch Adam.

### Training Update Accounting

For 10,000 samples and batch size 128:

$$
U=
\left\lceil
\frac{10000}{128}
\right\rceil
=
79
$$

Across five epochs:

$$
79\times5=395
$$

Each implementation performs 395 optimizer updates.

### Prediction Agreement

$$
A_{\text{agreement}}
=
\frac{1}{N}
\sum_{i=1}^{N}
\mathbb{1}
[\hat{y}_{i,\text{NumPy}}
=
\hat{y}_{i,\text{PyTorch}}]
$$

Prediction agreement does not necessarily establish prediction correctness.

### Classification Error Overlap

| Category | Interpretation |
|---|---|
| Both correct | Both models classify correctly |
| NumPy only correct | Only NumPy classifies correctly |
| PyTorch only correct | Only PyTorch classifies correctly |
| Both incorrect | Both models misclassify the sample |

The four categories account for all 10,000 official test samples.

### Numerical Precision Investigation

The notebook compares Float32 and Float64 inference using equivalent trained parameters.

The investigation includes:

- Raw parameter memory requirements.
- Probability differences.
- Prediction agreement.

It does not establish Float32 training stability.

### Computational Performance Benchmark

| Property | Value |
|---|---|
| Device | CPU |
| Batch size | 512 images |
| Warm-up iterations | 5 per framework |
| Recorded repetitions | 30 per framework |
| Total timing records | 60 |
| Numerical precision | Float64 |
| Timing method | perf_counter |

### Research Visualizations

#### Forward Propagation Comparison

![Forward Comparison](../figures/day09_forward_comparison.png)

#### Manual Gradients versus Autograd

![Gradient Comparison](../figures/day09_gradient_comparison.png)

#### Adam Update Comparison

![Adam Comparison](../figures/day09_adam_update_comparison.png)

#### Controlled Training

![Training Loss Comparison](../figures/day09_training_loss_comparison.png)

#### Classification Agreement

![Classification Error Overlap](../figures/day09_error_overlap.png)

#### Computational Performance

![Inference Latency Comparison](../figures/day09_inference_latency_comparison.png)

### Relevant Source Module

[pytorch_reference.py](../src/pytorch_reference.py)

### Principal Research Outputs

- Historical dataset and source recovery records.
- Initial parameter identity verification.
- Forward propagation comparisons.
- Cross-entropy comparisons.
- Manual gradient comparisons.
- Randomized gradient tests.
- L2 regularization comparisons.
- Fixed-mask dropout comparisons.
- Adam update comparisons.
- Gradient clipping comparisons.
- Controlled paired training histories.
- Framework benchmark metrics.
- Prediction agreement records.
- Classification error overlap.
- Numerical precision analysis.
- Computational performance measurements.
- Restored model verification.
- Research findings and limitations.

### Research Output Inventory

| Component | Count |
|---|---:|
| Randomized gradient comparisons | 80 |
| Adam update comparisons | 20 |
| Training epochs per implementation | 5 |
| Optimizer updates per implementation | 395 |
| Official test samples | 10,000 |
| Inference timing records | 60 |
| Research CSV files | 39 |
| Research figures | 12 |
| Reusable source modules | 17 |
| Final integrity checks | 42 |
| Verified artifact hashes | 73 |
| Complete archive files | 74 |

### Preserved Models

- [NumPy Comparison Checkpoint](../models/day09_numpy_comparison_checkpoint.json)
- [PyTorch Comparison Checkpoint](../models/day09_pytorch_comparison_checkpoint.pt)

### Research Evidence

- [Gradient Comparison](../experiments/pytorch_comparison_and_error_analysis/day09_gradient_comparison.csv)
- [Adam Update Comparison](../experiments/pytorch_comparison_and_error_analysis/day09_adam_update_comparison.csv)
- [Framework Test Metrics](../experiments/pytorch_comparison_and_error_analysis/day09_framework_test_metrics.csv)
- [Prediction Agreement](../experiments/pytorch_comparison_and_error_analysis/day09_prediction_agreement.csv)
- [Final Integrity Audit](../experiments/pytorch_comparison_and_error_analysis/day09_final_integrity_audit.csv)
- [Day 9 Experimental Artifacts](../experiments/pytorch_comparison_and_error_analysis/)

### Research Significance

Day 9 provides independent numerical evidence supporting the tested NumPy implementation.

Agreement with PyTorch strengthens confidence in the implemented mathematical operations.

It does not constitute a formal proof of correctness for every possible architecture or input.

---

## Day 10 — Final Reproducibility Audit and Application

### Notebook

[10_final_reproducibility_audit_and_application.ipynb](10_final_reproducibility_audit_and_application.ipynb)

### Research Title

Final Reproducibility Audit and Handwritten Digit Recognition Application

### Research Question

Can the historical research artifacts and trained models be recovered, verified and used in a standalone handwritten digit recognition application?

### Research Objectives

- Discover historical research archives.
- Investigate historical artifact integrity.
- Verify essential historical archives.
- Recover historical source modules.
- Preserve original dataset provenance.
- Recover historical dataset partitions.
- Restore Day 7 and Day 8 models.
- Compare candidate validation performance.
- Select the final application model.
- Reproduce historical benchmark metrics.
- Implement uploaded-image preprocessing.
- Implement verified model restoration.
- Implement standalone inference.
- Develop the Streamlit interface.
- Investigate invalid input handling.
- Verify individual inference consistency.
- Investigate transformed-image inference.
- Benchmark application inference.
- Package the standalone application.
- Preserve final research evidence.

### Historical Archive Audit

The historical audit investigates research archives from Days 1–9.

The verification procedure distinguishes between:

| Status | Interpretation |
|---|---|
| Verified | Recorded artifact hashes matched |
| Legacy readable | Archive readable without historical manifest coverage |
| Partial verification | Some historical artifacts lack verification coverage |
| Missing | Historical archive not discovered |
| Failed | Archive or fingerprint verification failed |

A readable archive is not automatically equivalent to a fully historically hash-verified archive.

### Essential Historical Archives

| Research Day | Required Evidence |
|---|---|
| Day 7 | Original MNIST dataset provenance, split manifest and trained model |
| Day 8 | Selected regularization-capable model and historical research records |
| Day 9 | Verified historical source modules and independent comparison evidence |

The original Day 10 notebook defines the exact essential archive verification requirements.

### Historical Source Recovery

The Day 10 workflow recovers seventeen reusable historical source modules.

Two new application modules are introduced:

- [image_preprocessing.py](../src/image_preprocessing.py)
- [application_inference.py](../src/application_inference.py)

The final implementation contains nineteen reusable source modules.

### Application Model Candidates

| Candidate | Origin | Training Samples |
|---|---|---:|
| Original MNIST network | Day 7 | 55,000 |
| Selected regularization-capable network | Day 8 | 55,000 |

### Model Selection Criterion

The final application model is selected using validation cross-entropy.

$$
M^*
=
\arg\min_{M\in\{M_7,M_8\}}
L_{\text{validation}}(M)
$$

The official test accuracy is not used directly for candidate ranking.

### Historical Metric Reproduction

The restored historical models are evaluated using the original official MNIST test partition.

The reproduction procedure investigates:

- Historical test accuracy.
- Reproduced test accuracy.
- Historical test cross-entropy.
- Reproduced test cross-entropy.
- Historical macro F1.
- Reproduced macro F1.

### Application Preprocessing

The final application converts uploaded images into MNIST-compatible representations.

    Uploaded PNG or JPEG image
                 |
                 v
    File validation
                 |
                 v
    Image decoding
                 |
                 v
    Grayscale conversion
                 |
                 v
    Background polarity detection
                 |
                 v
    Foreground cropping
                 |
                 v
    Proportional resizing
                 |
                 v
    Centered 28 × 28 image
                 |
                 v
    Flattening and normalization
                 |
                 v
    NumPy neural network inference

### Application Input Requirements

| Property | Requirement |
|---|---|
| Supported formats | PNG and JPEG |
| Maximum upload size | 5 MiB |
| Maximum image pixel count | 16 million |
| Expected content | One handwritten digit |
| Supported classes | 0–9 |
| Final image dimensions | 28 × 28 |
| Input features | 784 |
| Inference implementation | NumPy |

### Application Verification

| Verification | Scope |
|---|---|
| Historical candidate restoration | 2 models |
| Restored probability comparison | 256 samples |
| Image preprocessing verification | 5 checks |
| Invalid input verification | 10 tests |
| Individual inference consistency | 100 samples |
| Transformed-image inference | 10 samples |
| Standalone execution | Fresh Python process |
| Streamlit startup | Automated smoke test |
| Model fingerprint rejection | Incorrect fingerprint test |
| Individual inference timing | 30 repetitions |

### Individual Inference Consistency

Individual application predictions are compared against previously evaluated reference predictions.

The experiment verifies inference consistency rather than requiring every prediction to be correct.

### Transformed-Image Inference

Transformed MNIST samples are processed through the uploaded-image workflow.

These experiments investigate application functionality.

They do not constitute an independent external handwriting benchmark.

### Streamlit Startup Verification

The automated application test investigates:

- Successful initialization.
- Absence of startup exceptions.
- Absence of rendered startup errors.
- Expected application title.

The test does not establish complete browser interaction coverage.

### Model Fingerprint Verification

The final application verifies the selected model checkpoint against its recorded SHA-256 fingerprint.

A mismatched checkpoint is expected to be rejected.

### Application Performance Benchmark

| Property | Value |
|---|---|
| Device | CPU |
| Input | One prepared digit image |
| Warm-up iterations | 5 |
| Recorded repetitions | 30 |
| Timing method | perf_counter |

### Research Visualizations

#### Historical Artifact Verification

![Historical Artifact Verification](../figures/day10_historical_artifact_verification.png)

#### Application Model Selection

![Application Model Selection](../figures/day10_model_selection_comparison.png)

#### Historical Metric Reproduction

![Historical Metric Reproduction](../figures/day10_historical_metric_reproduction.png)

#### Final Classification Performance

![Final Confusion Matrix](../figures/day10_final_confusion_matrix.png)

#### Application Predictions

![Application Predictions](../figures/day10_application_digit_predictions.png)

#### Image Preprocessing

![Application Preprocessing](../figures/day10_application_preprocessing_pipeline.png)

#### Inference Latency

![Application Inference Latency](../figures/day10_application_inference_latency.png)

### Principal Research Outputs

- Historical archive discovery records.
- Historical archive audit.
- Historical artifact inventory.
- Essential archive verification.
- Historical source recovery records.
- Dataset verification.
- Candidate validation comparison.
- Final model selection record.
- Historical metric reproduction.
- Final benchmark metrics.
- Individual test predictions.
- Per-class classification metrics.
- Image preprocessing tests.
- Invalid input tests.
- Model restoration verification.
- Individual inference verification.
- Transformed-image inference tests.
- Standalone inference verification.
- Streamlit startup verification.
- Model fingerprint rejection test.
- Application inference latency.
- Final source inventory.
- Final research findings.
- Final research limitations.
- Final project summary.
- Artifact integrity manifest.
- Standalone application archive.

### Final Research Output Inventory

| Component | Count |
|---|---:|
| Historical research days audited | 9 |
| Essential historical archives | 3 |
| Historical source modules | 17 |
| New application source modules | 2 |
| Total reusable source modules | 19 |
| Candidate models restored | 2 |
| Image preprocessing checks | 5 |
| Invalid input checks | 10 |
| Individual inference consistency checks | 100 |
| Transformed-image inference tests | 10 |
| Inference timing trials | 30 |
| Research findings | 15 |
| Documented research limitations | 15 |
| Research CSV files | 29 |
| Research figures | 10 |
| Final integrity checks | 33 |
| Research artifact hashes | 69 |
| Complete research archive files | 70 |

The original execution-generated records remain authoritative for the final verification counts.

### Final Application Assets

- [Application Entry Point](../application/app.py)
- [Application Configuration](../application/application_config.json)
- [Final Application Model](../models/day10_application_model.json)
- [Image Preprocessing Module](../src/image_preprocessing.py)
- [Application Inference Module](../src/application_inference.py)
- [Application Requirements](../requirements.txt)
- [Application Documentation](../application/README.md)

### Research Evidence

- [Historical Archive Audit](../experiments/final_reproducibility_audit_and_application/day10_historical_archive_audit.csv)
- [Candidate Validation Comparison](../experiments/final_reproducibility_audit_and_application/day10_candidate_validation_comparison.csv)
- [Historical Metric Reproduction](../experiments/final_reproducibility_audit_and_application/day10_historical_metric_reproduction.csv)
- [Final Test Metrics](../experiments/final_reproducibility_audit_and_application/day10_final_test_metrics.csv)
- [Final Source Inventory](../experiments/final_reproducibility_audit_and_application/day10_final_source_inventory.csv)
- [Final Integrity Audit](../experiments/final_reproducibility_audit_and_application/day10_final_integrity_audit.csv)
- [Final Project Summary](../experiments/final_reproducibility_audit_and_application/day10_final_project_summary.json)
- [Day 10 Experimental Artifacts](../experiments/final_reproducibility_audit_and_application/)

### Research Significance

Day 10 consolidates the complete research programme into a verified standalone application.

The final milestone demonstrates that previously trained NumPy neural networks can be restored and used for practical inference without repeating historical training.

---

## Source Module Development

The research notebooks progressively develop nineteen reusable Python modules.

### Final Source Inventory

| No. | Module | Principal Responsibility |
|---:|---|---|
| 1 | activations.py | Activation functions |
| 2 | activation_backward.py | Activation derivatives |
| 3 | initialization.py | Parameter initialization |
| 4 | dense.py | Fully connected layers |
| 5 | network.py | Multilayer neural network |
| 6 | losses.py | Loss functions |
| 7 | gradient_check.py | Numerical gradient verification |
| 8 | optimizers.py | Gradient-based optimization |
| 9 | gradient_clipping.py | Gradient norm control |
| 10 | training.py | Training and early stopping |
| 11 | checkpointing.py | Model state preservation |
| 12 | evaluation.py | Classification evaluation |
| 13 | mnist_inference.py | MNIST-compatible inference |
| 14 | regularization.py | L2 and inverted dropout |
| 15 | regularized_network.py | Regularization-capable network |
| 16 | regularized_training.py | Regularized training |
| 17 | pytorch_reference.py | Independent reference implementation |
| 18 | image_preprocessing.py | Uploaded-image preprocessing |
| 19 | application_inference.py | Verified model restoration and inference |

### Source Module Growth

| Research Day | Reusable Source Modules |
|---|---:|
| Day 5 | 9 |
| Day 6 | 11 |
| Day 7 | 13 |
| Day 8 | 16 |
| Day 9 | 17 |
| Day 10 | 19 |

### Source Preservation

Later notebooks recover historical source modules from previous research archives.

The recovery workflow compares historical source fingerprints against recorded artifact manifests where available.

This reduces the risk of silently modifying earlier implementations during subsequent research.

### Source Documentation

[Complete Source Documentation](../src/README.md)

---

## Dataset Reproducibility

### Synthetic Dataset

Day 6 uses a synthetic nonlinear classification dataset containing 900 samples.

| Partition | Samples |
|---|---:|
| Training | 600 |
| Validation | 150 |
| Test | 150 |

### MNIST Dataset

Days 7–10 use the original MNIST handwritten digit benchmark.

| Partition | Samples |
|---|---:|
| Experimental training | 55,000 |
| Validation | 5,000 |
| Official test | 10,000 |
| Total | 70,000 |

### Controlled Training Subsets

Day 8 constructs a balanced training subset containing 10,000 images.

Each digit class contributes 1,000 images.

Day 9 recovers the exact Day 8 subset for the independent NumPy–PyTorch comparison.

### Dataset Usage Across Research Milestones

| Research Day | Training Samples | Validation Samples | Test Samples |
|---|---:|---:|---:|
| Day 6 | 600 | 150 | 150 |
| Day 7 | 55,000 | 5,000 | 10,000 |
| Day 8 tuning | 10,000 | 5,000 | Not used for tuning |
| Day 8 final training | 55,000 | 5,000 | 10,000 |
| Day 9 NumPy | 10,000 | 5,000 | 10,000 |
| Day 9 PyTorch | 10,000 | 5,000 | 10,000 |
| Day 10 | No additional training | 5,000 | 10,000 |

### Dataset Fingerprinting

Dataset identity is preserved using SHA-256 fingerprints.

Historical reproduction requires matching the original dataset archive and experimental split records.

### Dataset Separation

The research preserves training, validation and official test partitions separately.

The official test partition is excluded from gradient-based training and direct hyperparameter ranking.

Repeated test evaluation across research milestones remains a documented limitation.

### Dataset Documentation

[Complete Dataset Documentation](../data/README.md)

---

## Model Checkpoint Preservation

### Principal Historical Checkpoints

| Research Day | Model File |
|---|---|
| Day 6 | day06_best_model_checkpoint.json |
| Day 7 | day07_mnist_best_checkpoint.json |
| Day 8 | day08_selected_model_checkpoint.json |
| Day 9 | day09_numpy_comparison_checkpoint.json |
| Day 9 | day09_pytorch_comparison_checkpoint.pt |
| Day 10 | day10_application_model.json |

### Checkpoint Contents

Depending on the research milestone, checkpoints may preserve:

- Model architecture.
- Trainable weight matrices.
- Bias vectors.
- Activation configuration.
- Regularization configuration.
- Optimizer state.
- Completed training epoch.
- Experimental metadata.
- Dataset fingerprints.
- Split fingerprints.
- Random-number generator state.

### Checkpoint Restoration

Restoring a model requires a compatible implementation and serialization schema.

Historical evaluation additionally requires the original dataset and experimental partitions.

### Inference Restoration

Inference generally requires:

- Compatible model implementation.
- Model architecture.
- Trained parameters.
- Required model configuration.

### Training Restoration

Resuming historical training may additionally require:

- Optimizer state.
- Completed epoch.
- Random-number generator state.
- Historical training configuration.
- Batch ordering information.
- Early stopping state.

### Model Documentation

[Complete Model Documentation](../models/README.md)

---

## Research Artifact Organization

The notebooks generate multiple categories of research artifacts.

### Artifact Types

| Format | Principal Purpose |
|---|---|
| IPYNB | Research notebooks |
| PY | Reusable Python implementations |
| CSV | Structured experimental records |
| JSON | Configurations, checkpoints and summaries |
| PNG | Research visualizations |
| PT | PyTorch reference checkpoints |
| TXT | Dependency requirements |
| TOML | Application runtime configuration |
| MD | Research conclusions and documentation |
| ZIP | Complete research and application archives |

### GitHub Repository Organization

| Directory | Contents |
|---|---|
| notebooks/ | Original research notebooks |
| experiments/ | Numerical results and experimental evidence |
| figures/ | Research visualizations |
| models/ | Preserved model checkpoints |
| data/ | Dataset documentation and manifests |
| src/ | Reusable Python implementations |
| application/ | Final Streamlit application |

### Research Archive Structure

Later research archives generally contain:

    Research archive
    |
    |-- Experimental CSV records
    |-- Research configuration JSON files
    |-- Model checkpoint files
    |-- Research figures
    |-- Reusable source modules
    |-- Environment inventory
    |-- Research findings
    |-- Research limitations
    |-- Notebook conclusion
    `-- Artifact integrity manifest

The exact archive structure varies by research milestone.

### Artifact Integrity Manifest

Later research milestones preserve an artifact integrity manifest containing recorded SHA-256 fingerprints.

### Experiment Completion Record

The experiment completion record preserves information about the completed research archive.

Where available, it provides an additional historical reference for verifying the archive itself.

---

## Notebook Execution Instructions

### Method 1 — Google Colab

Google Colab is the original research execution environment.

#### Step 1 — Open the Notebook

Navigate to the desired notebook in the GitHub repository.

Download the IPYNB file or open it using Google Colab's GitHub notebook import functionality.

Google Colab:

https://colab.research.google.com/

#### Step 2 — Select Runtime

Select a CPU runtime.

The principal research experiments do not require GPU acceleration.

#### Step 3 — Connect Persistent Storage

Where required by the notebook, mount Google Drive.

```python
from google.colab import drive

drive.mount("/content/drive")
```

Authorize access through the displayed Google Drive authentication workflow.

#### Step 4 — Verify Project Storage

The following example inspects the expected project directory.

```python
from pathlib import Path

PROJECT_ROOT = Path(
    "/content/drive/MyDrive/"
    "NeuralNetwork-FromScratch"
)

if PROJECT_ROOT.is_dir():

    print("Project directory:", PROJECT_ROOT)

    for path in sorted(PROJECT_ROOT.iterdir()):
        print(path.name)

else:

    print(
        "Project directory not found. "
        "Inspect the notebook storage configuration."
    )
```

Use the exact project path defined by the notebook.

Do not create an empty replacement directory and assume historical artifacts have been recovered.

#### Step 5 — Install Dependencies

Use the dependency installation cell provided by the original notebook.

For a general research environment, common dependencies include:

```python
%pip install numpy pandas matplotlib pillow tabulate threadpoolctl
```

Day 9 additionally requires PyTorch.

```python
%pip install torch
```

Day 10 additionally requires Streamlit.

```python
%pip install streamlit
```

These commands illustrate the required libraries.

For exact historical reproduction, use the recorded dependency versions.

#### Step 6 — Restart Runtime When Required

If package installation changes libraries already imported into the notebook, a runtime restart may be necessary.

After restarting:

1. Reconnect persistent storage.
2. Re-execute environment preparation.
3. Re-execute configuration cells.
4. Recover historical artifacts.
5. Continue in the intended execution order.

#### Step 7 — Execute Notebook Cells

Execute the cells sequentially.

The notebook's mathematical explanations belong in Markdown cells.

Executable Python belongs in code cells.

Terminal commands require appropriate notebook shell syntax or subprocess execution.

#### Step 8 — Review Experimental Results

Inspect:

- Numerical outputs.
- Training histories.
- Validation metrics.
- Test metrics.
- Research figures.
- Verification tables.
- Research findings.
- Research limitations.

#### Step 9 — Complete the Integrity Audit

Run the notebook's final integrity verification cells.

Investigate any failed checks before treating the research milestone as verified.

#### Step 10 — Preserve the Research Archive

Retain the generated research archive and completion record in persistent storage.

These files may be required by subsequent notebooks.

---

### Method 2 — Local Jupyter Notebook

The notebooks can also be adapted for local execution.

The original Google Colab storage and archive recovery paths may require modification.

#### Step 1 — Obtain the Repository

Download or clone the NeuralNetwork-FromScratch repository.

```bash
git clone REPOSITORY_URL
```

Replace REPOSITORY_URL with the actual GitHub repository URL.

```bash
cd NeuralNetwork-FromScratch
```

#### Step 2 — Create a Virtual Environment

```bash
python -m venv .venv
```

#### Step 3 — Install Research Dependencies

Windows:

```powershell
.\.venv\Scripts\python.exe -m pip install numpy pandas matplotlib pillow tabulate threadpoolctl notebook ipykernel
```

Linux and macOS:

```bash
.venv/bin/python -m pip install numpy pandas matplotlib pillow tabulate threadpoolctl notebook ipykernel
```

Install PyTorch when reproducing Day 9.

Install Streamlit when reproducing Day 10 application experiments.

#### Step 4 — Register a Notebook Kernel

Windows:

```powershell
.\.venv\Scripts\python.exe -m ipykernel install --user --name neural-network-from-scratch --display-name "NeuralNetwork-FromScratch"
```

Linux and macOS:

```bash
.venv/bin/python -m ipykernel install --user --name neural-network-from-scratch --display-name "NeuralNetwork-FromScratch"
```

#### Step 5 — Launch Jupyter

Windows:

```powershell
.\.venv\Scripts\python.exe -m notebook
```

Linux and macOS:

```bash
.venv/bin/python -m notebook
```

#### Step 6 — Select the Research Kernel

Select the NeuralNetwork-FromScratch kernel.

#### Step 7 — Adapt Storage Paths

Replace Google Colab-specific storage paths with appropriate local paths.

Preserve the original archive contents and historical fingerprints.

#### Step 8 — Execute the Notebooks

Follow the intended Days 1–10 execution order.

Local execution compatibility may require environment-specific adjustments.

---

### Method 3 — Reproduce Only the Final Application

The complete historical research programme does not need to be repeated for ordinary application inference.

Obtain the final model checkpoint, application configuration, reusable source modules and application dependencies.

From the repository root:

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

---

## Interrupted Execution Recovery

### Runtime Disconnection

Cloud notebook runtimes may disconnect during long-running experiments.

Variables stored only in runtime memory may be lost.

Persistent research artifacts and checkpoints support recovery where implemented.

### Recovery Procedure

1. Reconnect the notebook runtime.
2. Mount persistent storage.
3. Restore the original research configuration.
4. Recover historical source modules.
5. Verify the dataset fingerprint.
6. Verify the historical split manifest.
7. Locate the relevant persistent checkpoint.
8. Verify checkpoint compatibility.
9. Restore the model and optimizer state where supported.
10. Continue from the appropriate documented execution point.

### Important Checkpoint Considerations

Before resuming training, verify:

- Research run identity.
- Model architecture.
- Dataset identity.
- Dataset partition identity.
- Optimizer configuration.
- Completed epoch.
- Relevant random-number generator state.
- Training history.
- Early stopping state.

Do not combine checkpoints from incompatible experimental runs.

### Missing Runtime Variables

If a notebook reports a NameError, the required variable may not have been initialized in the current runtime.

Re-execute the original cell responsible for creating the variable and any required prerequisite cells.

Do not create arbitrary replacement variables merely to make later integrity checks pass.

### Partial Artifact Generation

If execution stops before all required artifacts are generated, inspect the notebook's missing-artifact report.

Regenerate the missing artifacts from their original numerical records or corresponding experiment cells.

Do not create empty placeholder files to satisfy file-existence assertions.

---

## Research Integrity Verification

### Verification Principles

The research uses multiple forms of verification.

| Verification Type | Purpose |
|---|---|
| Mathematical reference calculations | Investigate elementary computational correctness |
| Numerical gradient checking | Verify analytical derivatives |
| Shape verification | Confirm expected array dimensions |
| Parameter accounting | Verify trainable parameter counts |
| Optimizer equation verification | Investigate parameter update correctness |
| Dataset verification | Establish historical dataset identity |
| Split verification | Preserve experimental partitions |
| Checkpoint restoration | Verify restored model behaviour |
| Independent framework comparison | Investigate numerical agreement |
| Application verification | Investigate inference and input handling |
| Artifact fingerprinting | Establish file identity |
| Historical archive auditing | Investigate historical evidence coverage |

### Historical Verification Inventory

| Research Day | Integrity Checks | Artifact Hashes |
|---|---:|---:|
| Day 5 | 29 | 56 |
| Day 6 | 23 | See historical manifest |
| Day 7 | 41 | 63 |
| Day 8 | 39 | 66 |
| Day 9 | 42 | 73 |
| Day 10 | 33 | 69 |

The table combines reported completion results and notebook verification inventories.

Consult the original final integrity audit and completion record for each research milestone to confirm the executed results.

### SHA-256 Fingerprinting

A SHA-256 fingerprint establishes whether a file matches a recorded reference.

```python
import hashlib
from pathlib import Path

def sha256_file(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()
```

Example usage:

```python
path = Path("research_artifact.csv")

if path.is_file():

    print(
        "SHA-256:",
        sha256_file(path)
    )
```

### Verify a Research Archive

The following example verifies an archive against an embedded artifact integrity manifest.

It assumes the later notebook manifest schema containing filename and sha256 columns.

```python
import hashlib
import re
import zipfile
from pathlib import Path

import pandas as pd

archive_path = Path(
    "neural_network_day10_exports.zip"
)

manifest_name = (
    "artifact_integrity_manifest.csv"
)

if not archive_path.is_file():

    raise FileNotFoundError(
        archive_path
    )

with zipfile.ZipFile(archive_path) as archive:

    damaged_member = archive.testzip()

    if damaged_member is not None:

        raise RuntimeError(
            f"Damaged archive member: "
            f"{damaged_member}"
        )

    names = archive.namelist()

    if len(names) != len(set(names)):

        raise RuntimeError(
            "Duplicate archive members detected."
        )

    if manifest_name not in names:

        raise RuntimeError(
            "Historical artifact manifest unavailable."
        )

    manifest = pd.read_csv(
        archive.open(manifest_name)
    )

    required_columns = {
        "filename",
        "sha256"
    }

    if not required_columns.issubset(
        manifest.columns
    ):

        raise ValueError(
            "Unexpected manifest schema."
        )

    if manifest.empty:

        raise ValueError(
            "Artifact manifest is empty."
        )

    if not manifest["filename"].is_unique:

        raise ValueError(
            "Duplicate manifest filenames."
        )

    failures = []

    verified_count = 0

    for row in manifest.itertuples(
        index=False
    ):

        filename = str(row.filename)

        expected_hash = str(
            row.sha256
        ).lower()

        if not re.fullmatch(
            r"[0-9a-f]{64}",
            expected_hash
        ):

            failures.append(
                f"Invalid hash: {filename}"
            )

            continue

        if filename not in names:

            failures.append(
                f"Missing artifact: {filename}"
            )

            continue

        actual_hash = hashlib.sha256(
            archive.read(filename)
        ).hexdigest()

        if actual_hash != expected_hash:

            failures.append(
                f"Hash mismatch: {filename}"
            )

        else:

            verified_count += 1

    covered_members = set(
        manifest["filename"].astype(str)
    )

    uncovered_members = (
        set(names)
        - covered_members
        - {manifest_name}
    )

    if failures:

        raise RuntimeError(
            "\n".join(failures)
        )

    print(
        "Verified artifact hashes:",
        verified_count
    )

    print(
        "Uncovered archive members:",
        sorted(uncovered_members)
    )

    if uncovered_members:

        print(
            "Manifest-covered artifacts verified; "
            "additional members are not hash-verified."
        )

    else:

        print(
            "All listed archive artifacts verified."
        )
```

This example does not independently authenticate the embedded manifest.

For stronger historical verification, compare the complete archive fingerprint against the separately preserved experiment completion record.

### Verify Notebook File Structure

Jupyter notebooks use a structured JSON representation.

The following example investigates whether the ten expected notebook files are present and structurally readable.

```python
import json
from pathlib import Path

NOTEBOOK_DIR = Path("notebooks")

notebook_files = sorted(
    NOTEBOOK_DIR.glob("*.ipynb")
)

if len(notebook_files) != 10:

    raise RuntimeError(
        f"Expected 10 notebooks; "
        f"found {len(notebook_files)}."
    )

for path in notebook_files:

    notebook = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(
        notebook.get("cells"),
        list
    ):

        raise ValueError(
            f"Invalid notebook cells: "
            f"{path.name}"
        )

    if "nbformat" not in notebook:

        raise ValueError(
            f"Missing notebook format: "
            f"{path.name}"
        )

    print(
        "Readable:",
        path.name,
        "| Cells:",
        len(notebook["cells"])
    )

print(
    "Notebook structure inspection: PASS"
)
```

Structural readability does not establish successful execution or scientific correctness.

### Inspect Saved Notebook Errors

The following example searches saved notebook outputs for recorded execution errors.

```python
import json
from pathlib import Path

NOTEBOOK_DIR = Path("notebooks")

notebook_files = sorted(
    NOTEBOOK_DIR.glob("*.ipynb")
)

if not notebook_files:

    raise FileNotFoundError(
        "No notebook files found."
    )

error_records = []

for path in notebook_files:

    notebook = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    for index, cell in enumerate(
        notebook.get("cells", []),
        start=1
    ):

        if cell.get("cell_type") != "code":

            continue

        for output in cell.get(
            "outputs",
            []
        ):

            if output.get(
                "output_type"
            ) == "error":

                error_records.append({
                    "notebook": path.name,
                    "cell": index,
                    "error_type": output.get(
                        "ename"
                    ),
                    "message": output.get(
                        "evalue"
                    )
                })

if error_records:

    for record in error_records:

        print(record)

else:

    print(
        "No saved error outputs detected."
    )
```

An absence of saved error outputs does not prove that every notebook cell has been executed successfully.

Some notebooks may intentionally preserve historical debugging records.

### Research Integrity Interpretation

Matching file fingerprints establish file identity relative to recorded references.

They do not independently establish:

- Scientific correctness.
- Universal mathematical correctness.
- Model generalization.
- Research originality.
- Absence of software defects.
- Authenticity of an untrusted manifest.
- Production-grade application reliability.

---

## GitHub Publication Workflow

The project separates notebooks, experimental evidence, visualizations, models and reusable source implementations.

### Step 1 — Complete the Research Notebook

Execute the required research cells.

Review the numerical results and verification records.

### Step 2 — Save the Notebook

Preserve the notebook using its corresponding research milestone filename.

For example:

    07_mnist_handwritten_digit_classification.ipynb

### Step 3 — Preserve the Research Archive

Download or recover the generated research archive.

Retain its original contents and completion record.

### Step 4 — Extract Research Artifacts

Extract the archive into a separate directory.

Do not modify historical files unnecessarily.

### Step 5 — Organize the Repository

| Artifact | Destination |
|---|---|
| Research notebook | notebooks/ |
| Experimental CSV records | Corresponding experiments/ subdirectory |
| Research figures | figures/ |
| Model checkpoints | models/ |
| Dataset provenance | data/ |
| Dataset manifests | data/ |
| Python source modules | src/ |
| Application entry point | application/ |
| Application configuration | application/ |
| Dependency requirements | Repository root |
| Streamlit runtime configuration | .streamlit/config.toml |

The original archive may use a flat export structure.

GitHub publication reorganizes the artifacts according to their responsibilities.

### Step 6 — Preserve Historical Fingerprints

When uploading existing artifacts, preserve their original contents.

Changing encoding, line endings or serialization formatting can change SHA-256 fingerprints.

### Step 7 — Use Descriptive Commit Messages

Commit messages should identify the research milestone and principal contribution.

### Research Notebook Commit Messages

| Day | Suggested Commit Message |
|---|---|
| 1 | Add Day 1 mathematical foundations and artificial neuron research notebook |
| 2 | Add Day 2 activation functions and multilayer forward propagation notebook |
| 3 | Add Day 3 loss functions and numerical gradient verification notebook |
| 4 | Add Day 4 manual backpropagation from first principles notebook |
| 5 | Add Day 5 optimization algorithms and gradient clipping experiments |
| 6 | Add Day 6 complete trainable neural network and checkpoint verification |
| 7 | Add Day 7 MNIST handwritten digit classification research notebook |
| 8 | Add Day 8 hyperparameter tuning and regularization research notebook |
| 9 | Add Day 9 independent PyTorch comparison and error analysis notebook |
| 10 | Add Day 10 final reproducibility audit and handwritten digit recognition application |

### Experimental Artifact Commit Messages

Examples:

    Add Day 7 MNIST training histories, dataset verification and benchmark results

    Add Day 8 hyperparameter comparison, regularization verification and selected model evidence

    Add Day 9 independent numerical comparisons and computational performance records

    Add Day 10 historical audit, application verification and final research summary

### Figure Commit Messages

Examples:

    Add Day 7 MNIST training and classification research visualizations

    Add Day 8 hyperparameter and regularization comparison figures

    Add Day 9 NumPy and PyTorch numerical comparison figures

    Add Day 10 historical reproducibility and application visualizations

### Step 8 — Verify Published Files

After publication, verify:

- Notebook filenames.
- Notebook readability.
- Experimental artifact availability.
- Research figure availability.
- Model checkpoint availability.
- Source module availability.
- Dataset manifest availability.
- Application configuration availability.
- Relative documentation links.

### Step 9 — Preserve Research Transparency

Do not publish fabricated experimental results.

Do not replace failed verification records with arbitrary successful values.

Intentional corrections should be documented through version control.

---

## Troubleshooting

### 1. Google Drive Not Mounted

Possible cause:

The persistent storage environment has not been initialized.

Resolution:

```python
from google.colab import drive

drive.mount("/content/drive")
```

Re-execute the notebook's storage configuration cells.

### 2. Historical Archive Not Found

Possible causes:

- Incorrect project path.
- Incorrect research directory.
- Missing archive.
- Incomplete previous milestone.

Resolution:

Inspect the original storage configuration and recover the required historical archive.

### 3. Historical Manifest Unavailable

A historical archive may be readable without containing an original artifact integrity manifest.

Do not automatically classify the archive as fully historically verified.

Record the actual verification coverage.

### 4. Historical SHA-256 Mismatch

Possible causes:

- Modified artifact.
- Incorrect historical version.
- Incomplete file recovery.
- Encoding or line-ending changes.

Resolution:

Recover the original artifact and compare it against the recorded reference.

Do not replace the expected hash merely to bypass verification.

### 5. NameError

Example:

    NameError: name 'variable_name' is not defined

Possible causes:

- Required cell was skipped.
- Runtime was restarted.
- Earlier cell failed.
- Variable was created under a different name.

Resolution:

Locate and execute the original variable initialization cell.

Verify that its prerequisites completed successfully.

### 6. IncompleteInputError

Possible cause:

A Python cell was copied incompletely.

Resolution:

Replace the incomplete cell with the complete original code.

Check for unfinished expressions, brackets, strings and indentation blocks.

### 7. SyntaxError

Possible causes:

- Terminal command pasted into Python code.
- Markdown explanation pasted into a code cell.
- Incomplete Python syntax.

Resolution:

Place explanations in Markdown cells.

Use notebook shell syntax for shell commands.

For example:

```python
%pip install numpy
```

A terminal command such as the following belongs in a terminal:

```bash
python -m streamlit run application/app.py
```

### 8. ModuleNotFoundError

Possible causes:

- Missing dependency.
- Incorrect Python environment.
- Source directory missing from the import path.

Resolution:

Install the required dependency in the active notebook environment.

Verify that historical source modules were recovered correctly.

### 9. Dataset Download Failure

Possible causes:

- Network interruption.
- Unavailable upstream source.
- Incomplete archive download.

Resolution:

Recover the original dataset archive or download it again from the documented source.

Verify the dataset fingerprint before historical evaluation.

### 10. Dataset Fingerprint Mismatch

Possible cause:

The recovered dataset differs from the original experimental archive.

Resolution:

Recover the original verified dataset.

Do not silently replace historical dataset provenance.

### 11. Incorrect Dataset Split Size

Possible causes:

- Incorrect partition reconstruction.
- Incorrect class sampling.
- Missing dataset records.
- Incompatible historical manifest.

Resolution:

Inspect the original dataset and split manifest.

Verify sample counts, unique indices and partition membership.

### 12. Missing Research Figure

Possible cause:

The corresponding figure-generation cell did not complete successfully.

Resolution:

Regenerate the missing figure using its original numerical records.

Verify the expected filename, image readability and required export properties.

### 13. Missing Experimental CSV

Possible cause:

The experiment or export cell was skipped or failed.

Resolution:

Recover the original experimental DataFrame or re-execute the corresponding experiment.

Do not generate arbitrary placeholder results.

### 14. Failed Numerical Gradient Verification

Possible causes:

- Incorrect analytical derivative.
- Incorrect batch averaging.
- Inappropriate finite-difference perturbation.
- Nondifferentiable activation point.
- Floating-point instability.

Resolution:

Investigate the mathematical implementation and numerical conditions.

Do not increase tolerances solely to conceal an implementation error.

### 15. Nonfinite Training Loss

Possible causes:

- Excessive learning rate.
- Numerical overflow.
- Invalid input values.
- Incorrect gradient scaling.
- Incompatible parameter state.

Resolution:

Inspect input arrays, intermediate activations, loss values and gradients.

### 16. Early Stopping Verification Failure

Possible causes:

- Incorrect patience accounting.
- Incorrect minimum improvement convention.
- Incorrect expected stopping epoch.
- Inconsistent checkpoint selection.

Resolution:

Inspect the early stopping implementation and unit-test sequence.

Confirm the expected behaviour mathematically.

### 17. Checkpoint Restoration Failure

Possible causes:

- Incorrect model class.
- Incompatible checkpoint schema.
- Missing optimizer state.
- Incorrect architecture.
- Modified source implementation.

Resolution:

Recover the corresponding historical checkpoint and compatible source modules.

### 18. Training Interrupted

Possible cause:

Notebook runtime disconnection or resource exhaustion.

Resolution:

Recover the latest compatible persistent checkpoint where supported.

Verify its training configuration before resuming.

### 19. PyTorch Numerical Comparison Failure

Possible causes:

- Incorrect weight orientation.
- Different initial parameters.
- Different loss reduction.
- Different numerical precision.
- Different optimizer settings.
- Different batch ordering.

Resolution:

Verify the controlled experimental conditions before interpreting numerical differences.

### 20. Application Requirements File Not Found

Possible cause:

The installation command was executed from an incorrect directory.

Resolution:

Locate the generated requirements.txt file.

Use its actual path.

For notebook execution:

```python
import subprocess
import sys
from pathlib import Path

requirements_path = Path(
    "requirements.txt"
).resolve()

if not requirements_path.is_file():

    raise FileNotFoundError(
        requirements_path
    )

subprocess.check_call([
    sys.executable,
    "-m",
    "pip",
    "install",
    "-r",
    str(requirements_path)
])
```

If the requirements file is stored in a notebook export directory, use that directory's actual path instead.

### 21. Streamlit Application Cannot Be Opened

Possible cause:

The application is running inside a remote notebook environment.

Google Colab's localhost is not the user's local computer.

Resolution:

Use the notebook's automated Streamlit startup verification.

For ordinary interactive use, run the extracted application locally.

### 22. Final Integrity Audit Failure

Possible causes:

- Missing artifact.
- Failed numerical verification.
- Incomplete experiment.
- Incorrect historical dependency.
- Fingerprint mismatch.

Resolution:

Inspect the failed verification record.

Correct the underlying issue.

Re-execute the relevant verification procedure.

Do not force the final audit to pass by replacing failed conditions with True.

### 23. Archive Verification Failure

Possible causes:

- Missing archive members.
- Duplicate filenames.
- Invalid manifest.
- Corrupted ZIP archive.
- SHA-256 mismatch.

Resolution:

Investigate the archive inventory and original exported artifacts.

Regenerate the archive only after the required artifacts have been verified.

---

## Research Findings

The completed research programme investigates the following findings within its documented experimental conditions.

### Mathematical Foundations

Artificial neurons can be represented using weighted sums, biases and activation functions.

Dense neural network layers can be implemented using elementary matrix operations.

### Nonlinear Representation

Nonlinear activation functions allow multilayer neural networks to represent relationships beyond compositions of affine transformations.

### Numerical Gradient Verification

Finite-difference approximations provide an independent numerical method for investigating analytical derivative correctness.

### Manual Backpropagation

The chain rule can be implemented explicitly to calculate neural network parameter gradients.

### Optimization

Gradient-based optimization algorithms can update trainable neural network parameters without relying on high-level deep learning frameworks.

### Complete Training Infrastructure

Forward propagation, loss computation, manual backpropagation and optimization can be integrated into a reusable training pipeline.

### Nonlinear Classification

Multilayer neural networks provide a mechanism for learning nonlinear synthetic classification relationships.

### MNIST Classification

The NumPy neural network can be trained and evaluated on the MNIST handwritten digit benchmark.

### Hyperparameter Investigation

Learning rate, batch size, architecture and regularization can be investigated through controlled experimental comparisons.

### Regularization

L2 regularization and inverted dropout can be implemented directly using NumPy.

Their mathematical behaviour can be investigated through numerical verification.

### Independent Numerical Verification

The tested NumPy computations can be compared against equivalent PyTorch operations under controlled conditions.

### Historical Reproducibility

Preserved source modules, dataset fingerprints, split manifests and model checkpoints support historical experiment reproduction.

### Practical Application

A previously trained NumPy neural network can be integrated into a standalone handwritten digit recognition application.

### Authoritative Research Results

The actual measured accuracy, loss, macro F1, prediction agreement, selected model architecture and inference latency are preserved in the original experimental records.

[Final Project Summary](../experiments/final_reproducibility_audit_and_application/day10_final_project_summary.json)

No unsupported state-of-the-art performance claim is made.

---

## Research Limitations

### 1. Educational Research Scope

The project prioritizes mathematical understanding, transparent implementation and reproducible experimentation.

It is not intended to establish superiority over optimized production deep learning frameworks.

### 2. Limited Architecture Coverage

The principal models use fully connected neural network architectures.

Convolutional architectures are not investigated in the completed research programme.

### 3. Synthetic Dataset Generalization

Synthetic classification experiments provide controlled research environments.

They do not establish equivalent performance on naturally occurring datasets.

### 4. Limited Hyperparameter Search

Day 8 investigates twelve configurations.

The research does not establish globally optimal hyperparameters.

### 5. Reduced Tuning Dataset

The tuning experiments use a 10,000-image training subset.

Configuration rankings may differ under full-dataset training.

### 6. Unequal Optimizer Update Counts

Different batch sizes produce different optimizer update counts under fixed-epoch training.

The batch-size comparison does not isolate batch size from update frequency.

### 7. Limited Training Duration

The tuning and paired framework comparisons use five training epochs.

Longer-term convergence behaviour is not comprehensively investigated.

### 8. Single Principal Random Seed

The principal experiments use a fixed random seed.

Comprehensive multi-seed statistical robustness has not been established.

### 9. Repeated Validation Usage

Repeated validation-based configuration selection may introduce validation-specific selection bias.

### 10. Repeated Official Test Evaluation

The official MNIST test partition is evaluated across several research milestones.

It should not be interpreted as a completely untouched final benchmark for the entire research programme.

### 11. Historical Benchmark Comparability

Days 7 and 8 use 55,000 training samples.

Day 9 uses 10,000 training samples.

Historical performance differences cannot be attributed exclusively to framework choice.

### 12. Numerical Verification Scope

Agreement with numerical differentiation and PyTorch supports correctness under the tested conditions.

It does not establish universal mathematical correctness.

### 13. Numerical Precision Scope

The principal research uses Float64.

The Float32 inference investigation does not establish Float32 training stability.

### 14. Computational Benchmark Limitations

Timing measurements depend on hardware, numerical libraries, thread configuration and runtime conditions.

They do not establish universal framework performance rankings.

### 15. Statistical Significance

The principal experimental comparisons are descriptive.

Comprehensive statistical significance testing is not performed.

### 16. Historical Archive Availability

Historical verification depends on original archives, manifests and completion records.

Legacy readable archives without historical manifests cannot automatically be classified as fully hash-verified.

### 17. Notebook Environment Dependence

The original research workflow uses Google Colab and Google Drive.

Local execution may require environment-specific adaptations.

### 18. Package Version Dependence

Different dependency versions may produce numerical, compatibility or rendering differences.

### 19. External Handwriting Evaluation

The final application is trained on MNIST.

The research does not include a large independent collection of newly captured handwriting.

### 20. Application Generalization

Uploaded handwriting may differ from MNIST in lighting, orientation, stroke thickness, contrast and background complexity.

### 21. Confidence Calibration

The maximum predicted class probability is not necessarily a calibrated estimate of prediction correctness.

### 22. Out-of-Distribution Detection

The classifier may assign a digit class to unrelated images.

Comprehensive non-digit detection is not implemented.

### 23. Application Testing Coverage

Automated preprocessing, inference and startup tests do not establish complete browser interaction coverage.

### 24. Production Deployment

The final application is an educational research demonstration.

It is not presented as a production-grade recognition service.

---

## Future Research

The completed ten-day research programme establishes a foundation for further investigations.

### Mathematical Research

- Additional activation functions.
- Higher-order derivative investigation.
- Expanded numerical gradient verification.
- Deep-network gradient propagation.
- Numerical stability under extreme inputs.

### Neural Network Architecture

- Convolutional neural networks from scratch.
- Pooling layers.
- Batch normalization.
- Residual connections.
- Deeper configurable architectures.
- Parameter-efficient networks.

### Optimization Research

- Learning rate scheduling.
- Additional optimizer implementations.
- Decoupled weight decay.
- Equal-update-budget comparisons.
- Gradient noise investigation.
- Multi-seed convergence experiments.

### Regularization Research

- Expanded L2 coefficient comparisons.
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
- Memory profiling.

### Dataset Research

- Fashion-MNIST classification.
- Extended handwritten character recognition.
- Independent external handwriting evaluation.
- Dataset shift investigation.
- Near-duplicate image detection.
- Independent final holdout evaluation.

### Independent Verification

- Additional PyTorch architecture comparisons.
- Broader randomized gradient tests.
- Multi-seed framework comparisons.
- GPU-based reference benchmarking.
- Automated regression testing.

### Application Research

- Interactive digit drawing.
- Improved foreground segmentation.
- Center-of-mass digit alignment.
- Multi-digit recognition.
- Confidence calibration.
- Out-of-distribution detection.
- Public application deployment.

### Software Engineering

- Formal Python package structure.
- Dedicated automated test suite.
- Continuous integration.
- Expanded type annotations.
- Automated API documentation.
- Versioned model configuration.
- Automated reproducibility reports.

These are proposed future research directions rather than completed milestones.

---

## Related Project Documentation

| Documentation | Description |
|---|---|
| [Main Project README](../README.md) | Complete research overview |
| [Dataset Documentation](../data/README.md) | Dataset provenance and reproducible partitions |
| [Experimental Documentation](../experiments/README.md) | Experimental methodology and numerical evidence |
| [Research Figures](../figures/README.md) | Research visualization documentation |
| [Model Documentation](../models/README.md) | Model architectures and checkpoint restoration |
| [Source Documentation](../src/README.md) | Nineteen reusable Python modules |
| [Application Documentation](../application/README.md) | Installation and practical inference |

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

### Matplotlib

Hunter, J. D. (2007).

Matplotlib: A 2D Graphics Environment.

Computing in Science & Engineering, 9(3), 90–95.

https://doi.org/10.1109/MCSE.2007.55

### NumPy Documentation

https://numpy.org/doc/

### Python Documentation

https://docs.python.org/3/

### Pandas Documentation

https://pandas.pydata.org/docs/

### Matplotlib Documentation

https://matplotlib.org/stable/

### PyTorch Documentation

https://docs.pytorch.org/

### PyTorch Automatic Differentiation

https://docs.pytorch.org/docs/stable/autograd.html

### Pillow Documentation

https://pillow.readthedocs.io/

### Streamlit Documentation

https://docs.streamlit.io/

### Jupyter Documentation

https://docs.jupyter.org/

### Jupyter Notebook Format

https://nbformat.readthedocs.io/

### Google Colab

https://colab.research.google.com/

### Python Hashlib Documentation

https://docs.python.org/3/library/hashlib.html

### Python ZIP File Documentation

https://docs.python.org/3/library/zipfile.html

---

## Research Transparency

AI-assisted development, explanation and debugging were used throughout the research workflow.

The project preserves research notebooks, reusable source implementations, execution-generated experimental records, model checkpoints and artifact integrity manifests.

The objective is to support transparent investigation of the mathematical implementation and its measured behaviour.

Research findings should be evaluated within the documented experimental conditions.

The project does not claim:

- State-of-the-art benchmark performance.
- Universal mathematical correctness.
- Globally optimal hyperparameters.
- Universal optimizer superiority.
- Guaranteed real-world handwriting accuracy.
- Production-grade application reliability.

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
- Software engineering.
- Reproducible artificial intelligence research.

### Research Portfolio

NeuralNetwork-FromScratch forms part of an independent artificial intelligence learning and research portfolio.

The project complements HausaBridge, a Hausa–English machine translation research project investigating low-resource natural language processing.

Together, these projects investigate mathematical foundations, machine learning implementation, controlled experimentation, independent numerical verification and practical artificial intelligence applications.

---

## Acknowledgments

This research acknowledges the researchers and open-source communities responsible for the mathematical foundations, benchmark datasets and software libraries used throughout the project.

Special acknowledgment is given to:

- The MNIST dataset creators.
- The NumPy development community.
- The PyTorch development community.
- The Matplotlib development community.
- The Pandas development community.
- The Jupyter development community.
- The Streamlit development community.
- Researchers contributing to neural network mathematics.
- Researchers contributing to numerical optimization.
- The broader open-source artificial intelligence community.

---

## License

See the repository's [LICENSE](../LICENSE) file for applicable project licensing terms.

Third-party datasets, software libraries and referenced research materials remain subject to their respective licenses and usage conditions.

---

## Final Research Status

**Completed — Days 1–10**

### Research Milestone Inventory

| Component | Count |
|---|---:|
| Completed research milestones | 10 |
| Research notebooks | 10 |
| Reusable Python source modules | 19 |
| Synthetic classification samples | 900 |
| MNIST benchmark samples | 70,000 |
| Principal MNIST architecture parameters | 109,386 |
| Controlled hyperparameter configurations | 12 |
| Randomized independent gradient comparisons | 80 |
| Independent Adam update comparisons | 20 |
| Paired framework optimizer updates | 395 per implementation |
| Historical application model candidates | 2 |
| Individual application inference checks | 100 |
| Transformed-image inference tests | 10 |
| Standalone handwritten digit recognition applications | 1 |

### Research Completion Summary

| Research Milestone | Status |
|---|---|
| Mathematical foundations | Completed |
| Artificial neuron implementation | Completed |
| Activation function investigation | Completed |
| Multilayer forward propagation | Completed |
| Loss function implementation | Completed |
| Numerical gradient checking | Completed |
| Manual backpropagation | Completed |
| Gradient-based optimization | Completed |
| Gradient clipping | Completed |
| Complete neural network training | Completed |
| Early stopping | Completed |
| Persistent checkpointing | Completed |
| Synthetic nonlinear classification | Completed |
| MNIST classification | Completed |
| Hyperparameter tuning | Completed |
| L2 regularization | Completed |
| Inverted dropout | Completed |
| Independent PyTorch verification | Completed |
| Classification error analysis | Completed |
| Numerical precision investigation | Completed |
| Computational performance benchmarking | Completed |
| Historical reproducibility audit | Completed |
| Model restoration | Completed |
| Standalone application inference | Completed |
| Streamlit application development | Completed |

The original execution-generated experimental records remain authoritative for measured results and verification outcomes.

---

## Final Research Statement

NeuralNetwork-FromScratch demonstrates a progressive investigation of artificial neural networks through mathematical understanding, implementation from first principles, controlled experimentation, independent numerical verification and practical application development.

The research begins with elementary mathematical operations and develops reusable implementations of activation functions, dense layers, loss functions, manual backpropagation, optimization algorithms, training infrastructure and regularization.

The project subsequently applies the implemented neural network to MNIST classification and investigates its numerical behaviour using an independent PyTorch reference implementation.

The final research milestone consolidates the historical source modules, dataset provenance, trained checkpoints and experimental evidence into a standalone handwritten digit recognition application.

The principal contribution is an educational, modular and experimentally investigated NumPy neural network implementation supported by transparent research records.

The completed ten-notebook research programme provides a foundation for more advanced investigations into artificial intelligence, computer vision, deep learning architectures, numerical optimization and reproducible machine learning.

---

**NeuralNetwork-FromScratch**

*Mathematical understanding. Implementation from first principles. Controlled experimentation. Independent verification. Reproducible artificial intelligence.*

**Researcher: Darma**
