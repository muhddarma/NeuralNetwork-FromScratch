
# Source Code Documentation

## NeuralNetwork-FromScratch — Days 1–10

![Python](https://img.shields.io/badge/Python-3.x-blue)
![NumPy](https://img.shields.io/badge/NumPy-From%20Scratch-013243)
![Modules](https://img.shields.io/badge/Source%20Modules-19-success)
![PyTorch](https://img.shields.io/badge/PyTorch-Reference%20Verification-EE4C2C)
![Streamlit](https://img.shields.io/badge/Streamlit-Application-FF4B4B)
![Research](https://img.shields.io/badge/Research-Days%201--10-success)
![Integrity](https://img.shields.io/badge/Integrity-SHA256-blue)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

## Overview

This directory contains the reusable Python implementations developed throughout the NeuralNetwork-FromScratch research programme.

The project investigates artificial neural networks from their mathematical foundations to practical implementation, optimization, experimental evaluation, independent numerical verification and standalone application inference.

The principal neural network is implemented directly using Python and NumPy.

Rather than relying on high-level deep learning abstractions, the implementation explicitly performs the mathematical operations responsible for neural network learning.

These operations include:

- Parameter initialization.
- Dense layer transformations.
- Activation functions.
- Forward propagation.
- Loss computation.
- Analytical gradient calculation.
- Numerical gradient checking.
- Manual backpropagation.
- Gradient clipping.
- Gradient-based optimization.
- Mini-batch training.
- Early stopping.
- Persistent checkpointing.
- Multiclass evaluation.
- L2 regularization.
- Inverted dropout.
- Model restoration.
- Handwritten image preprocessing.
- Standalone inference.

PyTorch is introduced during Day 9 as an independent reference implementation.

The final Day 10 application performs neural network inference using NumPy without requiring PyTorch.

The completed project contains nineteen reusable Python source modules.

---

## Table of Contents

- [Source Directory Structure](#source-directory-structure)
- [Source Development Roadmap](#source-development-roadmap)
- [Software Architecture](#software-architecture)
- [Implementation Principles](#implementation-principles)
- [Complete Module Documentation](#complete-module-documentation)
- [Mathematical Foundations](#mathematical-foundations)
- [Neural Network Architecture](#neural-network-architecture)
- [Training Pipeline](#training-pipeline)
- [Regularization Pipeline](#regularization-pipeline)
- [Independent PyTorch Verification](#independent-pytorch-verification)
- [Application Inference Pipeline](#application-inference-pipeline)
- [Installation and Dependencies](#installation-and-dependencies)
- [Programmatic Usage](#programmatic-usage)
- [Model Restoration](#model-restoration)
- [Numerical Stability](#numerical-stability)
- [Testing and Verification](#testing-and-verification)
- [Source Code Integrity](#source-code-integrity)
- [Troubleshooting](#troubleshooting)
- [Development Guidelines](#development-guidelines)
- [Implementation Limitations](#implementation-limitations)
- [Future Development](#future-development)
- [References](#references)
- [Author](#author)

---

## Source Directory Structure

    src/
    |
    |-- activations.py
    |-- activation_backward.py
    |-- initialization.py
    |-- dense.py
    |-- network.py
    |-- losses.py
    |-- gradient_check.py
    |-- optimizers.py
    |-- gradient_clipping.py
    |-- training.py
    |-- checkpointing.py
    |-- evaluation.py
    |-- mnist_inference.py
    |-- regularization.py
    |-- regularized_network.py
    |-- regularized_training.py
    |-- pytorch_reference.py
    |-- image_preprocessing.py
    |-- application_inference.py
    |
    `-- README.md

### Complete Source Module Inventory

| No. | Module | Principal Responsibility |
|---:|---|---|
| 1 | [activations.py](activations.py) | Neural network activation functions |
| 2 | [activation_backward.py](activation_backward.py) | Activation derivatives and backward computations |
| 3 | [initialization.py](initialization.py) | Trainable parameter initialization |
| 4 | [dense.py](dense.py) | Fully connected neural network layers |
| 5 | [network.py](network.py) | Principal multilayer NumPy neural network |
| 6 | [losses.py](losses.py) | Loss functions and analytical gradients |
| 7 | [gradient_check.py](gradient_check.py) | Numerical gradient verification |
| 8 | [optimizers.py](optimizers.py) | Gradient-based optimization algorithms |
| 9 | [gradient_clipping.py](gradient_clipping.py) | Gradient norm calculation and clipping |
| 10 | [training.py](training.py) | Mini-batch training and early stopping |
| 11 | [checkpointing.py](checkpointing.py) | Model and optimizer state preservation |
| 12 | [evaluation.py](evaluation.py) | Classification evaluation and metrics |
| 13 | [mnist_inference.py](mnist_inference.py) | MNIST-compatible digit inference |
| 14 | [regularization.py](regularization.py) | L2 regularization and inverted dropout |
| 15 | [regularized_network.py](regularized_network.py) | Regularization-capable neural network |
| 16 | [regularized_training.py](regularized_training.py) | Regularized training and evaluation |
| 17 | [pytorch_reference.py](pytorch_reference.py) | Independent PyTorch reference implementation |
| 18 | [image_preprocessing.py](image_preprocessing.py) | Uploaded handwritten image preprocessing |
| 19 | [application_inference.py](application_inference.py) | Verified model restoration and application inference |

The corresponding Python files remain the authoritative definitions of their public interfaces, internal behaviour and supported arguments.

---

## Source Development Roadmap

| Day | Research Milestone | Principal Source Development |
|---|---|---|
| 1 | Mathematical Foundations and Artificial Neurons | Elementary numerical and perceptron computations |
| 2 | Activation Functions and Forward Propagation | Activation functions, initialization, dense layers and network construction |
| 3 | Loss Functions and Numerical Gradient Checking | Loss calculations and finite-difference verification |
| 4 | Backpropagation from First Principles | Activation derivatives and manual backward propagation |
| 5 | Gradient Descent and Optimization | Optimizers and gradient clipping |
| 6 | Complete Trainable Neural Network | Training loops, early stopping and checkpointing |
| 7 | MNIST Handwritten Digit Classification | Multiclass evaluation and digit inference |
| 8 | Hyperparameter Tuning and Regularization | L2, dropout and regularized neural network implementations |
| 9 | PyTorch Comparison and Error Analysis | Independent reference computations |
| 10 | Final Reproducibility Audit and Application | Image preprocessing and verified application inference |

### Source Module Growth

| Research Day | Reusable Modules |
|---|---:|
| Day 5 | 9 |
| Day 6 | 11 |
| Day 7 | 13 |
| Day 8 | 16 |
| Day 9 | 17 |
| Day 10 | 19 |

The earlier milestones progressively establish the mathematical and computational foundations required by later modules.

Historical source implementations are preserved and verified during subsequent research milestones.

---

## Software Architecture

### Conceptual Architecture

    Mathematical Foundations
    |
    |-- activations.py
    |-- activation_backward.py
    |-- initialization.py
    |-- losses.py
    |
    v
    Neural Network Components
    |
    |-- dense.py
    |-- network.py
    |-- gradient_check.py
    |
    v
    Optimization Components
    |
    |-- optimizers.py
    |-- gradient_clipping.py
    |
    v
    Training Infrastructure
    |
    |-- training.py
    |-- checkpointing.py
    |
    v
    Evaluation and Inference
    |
    |-- evaluation.py
    |-- mnist_inference.py
    |
    v
    Regularization Infrastructure
    |
    |-- regularization.py
    |-- regularized_network.py
    |-- regularized_training.py
    |
    v
    Independent Verification
    |
    |-- pytorch_reference.py
    |
    v
    Application Infrastructure
    |
    |-- image_preprocessing.py
    |-- application_inference.py
    |
    v
    Streamlit Application

This diagram represents the conceptual progression of the implementation.

It is not an exhaustive Python import dependency graph.

### Architectural Responsibilities

| Component | Responsibility |
|---|---|
| Mathematical layer | Activation functions, derivatives and loss functions |
| Neural network layer | Parameterized transformations and gradient propagation |
| Optimization layer | Parameter updates and gradient control |
| Training layer | Epoch execution, validation and checkpoint selection |
| Evaluation layer | Predictions and classification metrics |
| Regularization layer | L2 penalties and stochastic activation masking |
| Verification layer | Numerical and independent framework comparisons |
| Application layer | Image preparation, model restoration and prediction |

### Separation of Responsibilities

The modular architecture separates mathematical operations from higher-level training and application workflows.

This supports:

- Reusable implementations.
- Easier debugging.
- Independent component testing.
- Controlled experimental comparisons.
- Historical source preservation.
- Model restoration.
- Application development.
- Future architectural extensions.

---

## Implementation Principles

### Implementation from First Principles

The principal neural network performs its mathematical computations directly using NumPy.

The primary implementation does not use automatic differentiation for backpropagation.

Analytical gradients are explicitly calculated using the chain rule.

### Modular Design

Each reusable source module addresses a defined computational responsibility.

Related operations are grouped together to reduce unnecessary duplication.

### Numerical Verification

Mathematical operations are investigated using:

- Manually calculated reference values.
- Finite-difference gradient approximations.
- Controlled unit tests.
- Independent PyTorch comparisons.
- Model restoration checks.

### Reproducibility

The research uses documented experimental configurations, random seeds, dataset fingerprints and historical artifact manifests.

### Numerical Precision

Float64 is used in the principal MNIST experiments and controlled framework comparisons.

Day 9 additionally investigates Float32 inference.

### CPU Compatibility

The principal implementation supports CPU execution.

GPU acceleration is not required for the completed research workflow.

### Research Transparency

Implementation behaviour is evaluated using execution-generated numerical evidence.

Passing verification checks provides evidence supporting the tested conditions rather than a universal guarantee of correctness.

---

# Complete Module Documentation

## 1. activations.py

### Research Origin

Day 2 — Activation Functions and Forward Propagation.

### Purpose

Implements nonlinear activation functions used throughout the neural network.

Activation functions transform weighted inputs into intermediate or output representations.

Without nonlinear hidden activations, a composition of dense linear layers would remain an affine transformation.

### Principal Responsibilities

- Calculate activation outputs.
- Support nonlinear hidden representations.
- Convert output logits into class probabilities.
- Investigate numerical stability.
- Support multilayer forward propagation.

### Sigmoid Activation

$$
\sigma(z)=\frac{1}{1+e^{-z}}
$$

Sigmoid maps real-valued inputs into the interval between zero and one.

### Hyperbolic Tangent

$$
f(z)=\tanh(z)
$$

Tanh produces zero-centered outputs between negative one and positive one.

### ReLU Activation

$$
f(z)=\max(0,z)
$$

ReLU preserves positive inputs and maps negative inputs to zero.

### Softmax Activation

$$
p_i=
\frac{e^{z_i}}
{\sum_{j=1}^{K}e^{z_j}}
$$

A numerically stable formulation subtracts the maximum logit:

$$
p_i=
\frac{e^{z_i-z_{\max}}}
{\sum_{j=1}^{K}e^{z_j-z_{\max}}}
$$

This reduces the risk of exponential overflow.

### Verification Considerations

Activation functions can be investigated through:

- Output dimensions.
- Finite numerical values.
- Expected output ranges.
- Known mathematical reference values.
- Softmax probability normalization.
- Behaviour under extreme input values.

### Research Evidence

- [Day 2 Experiments](../experiments/activation_functions_and_forward_propagation/)
- [Day 2 Notebook](../notebooks/02_activation_functions_and_forward_propagation.ipynb)

[View activations.py](activations.py)

---

## 2. activation_backward.py

### Research Origin

Day 4 — Backpropagation from First Principles.

### Purpose

Implements activation derivatives and backward computations required for manual backpropagation.

### Principal Responsibilities

- Calculate activation derivatives.
- Transform upstream gradients.
- Support the chain rule.
- Propagate learning signals through hidden layers.
- Preserve gradient dimensions.

### Sigmoid Derivative

$$
\sigma'(z)=\sigma(z)(1-\sigma(z))
$$

### Tanh Derivative

$$
f'(z)=1-\tanh^2(z)
$$

### ReLU Derivative

$$
f'(z)=
\begin{cases}
1 & z>0\\
0 & z<0
\end{cases}
$$

ReLU is not differentiable at zero.

A practical implementation must adopt a defined derivative convention at that point.

### Backward Activation Computation

Given an upstream gradient:

$$
dA=\frac{\partial L}{\partial A}
$$

The corresponding preactivation gradient is:

$$
dZ=dA\odot f'(Z)
$$

Where the multiplication is element-wise.

### Softmax Consideration

Softmax derivatives involve interactions between output classes.

For categorical cross-entropy combined with softmax, the gradient can be simplified using the predicted probabilities and target distribution.

The implementation must preserve the correct loss-gradient scaling convention.

### Verification Considerations

- Analytical derivative comparison.
- Numerical finite-difference comparison.
- Gradient dimension consistency.
- Expected behaviour for positive and negative inputs.
- Finite gradient values.

### Research Evidence

- [Day 4 Experiments](../experiments/backpropagation_from_first_principles/)
- [Day 4 Notebook](../notebooks/04_backpropagation_from_first_principles.ipynb)

[View activation_backward.py](activation_backward.py)

---

## 3. initialization.py

### Research Origin

Day 2 — Activation Functions and Forward Propagation.

### Purpose

Provides trainable parameter initialization for dense neural network layers.

Initialization influences activation magnitudes, gradient propagation and optimization behaviour.

### Principal Responsibilities

- Initialize weight matrices.
- Initialize bias vectors.
- Support reproducible parameter generation.
- Preserve expected parameter dimensions.
- Support appropriate initialization strategies.

### Weight Matrix Dimensions

For a dense layer with n input features and m output neurons:

$$
W\in\mathbb{R}^{n\times m}
$$

### Bias Dimensions

$$
b\in\mathbb{R}^{m}
$$

The implementation may store biases using an equivalent broadcast-compatible shape.

### Xavier Initialization

A common Xavier uniform formulation is:

$$
W\sim U(-a,a)
$$

Where:

$$
a=\sqrt{\frac{6}{n_{\text{in}}+n_{\text{out}}}}
$$

### He Initialization

A common He normal formulation is:

$$
W\sim\mathcal{N}
\left(
0,\frac{2}{n_{\text{in}}}
\right)
$$

The second argument represents the variance.

### Initialization Interpretation

Xavier initialization is commonly associated with sigmoid and tanh activations.

He initialization is commonly associated with ReLU activations.

The exact strategies available in the project are defined by the source implementation.

### Reproducibility

The principal research experiments use documented random seeds.

Day 9 additionally transfers identical initial parameters between NumPy and PyTorch.

### Verification Considerations

- Expected weight dimensions.
- Expected bias dimensions.
- Finite parameter values.
- Reproducible initialization.
- Appropriate parameter accounting.

[View initialization.py](initialization.py)

---

## 4. dense.py

### Research Origin

Days 2–4 — Dense Layers and Backpropagation.

### Purpose

Implements fully connected neural network layers.

A dense layer transforms an input representation using trainable weights and biases.

### Forward Computation

$$
Z=XW+b
$$

$$
A=f(Z)
$$

### Input and Output Dimensions

For a batch containing N samples:

| Component | Shape |
|---|---|
| Input matrix | N × input width |
| Weight matrix | Input width × output width |
| Bias vector | Output width |
| Preactivation matrix | N × output width |
| Activation matrix | N × output width |

### Backward Computation

The weight gradient is:

$$
dW=X^TdZ
$$

The bias gradient is:

$$
db=\sum_i dZ_i
$$

The input gradient is:

$$
dX=dZW^T
$$

Batch averaging must be applied consistently according to the loss-gradient convention.

### Parameter Accounting

For n input features and m output neurons:

$$
P=nm+m
$$

### Principal Responsibilities

- Store trainable parameters.
- Calculate weighted inputs.
- Apply activation functions.
- Preserve intermediate values required for backpropagation.
- Calculate analytical parameter gradients.
- Propagate gradients to previous layers.
- Support model parameter preservation.

### Verification Considerations

- Forward output dimensions.
- Parameter dimensions.
- Weight-gradient dimensions.
- Bias-gradient dimensions.
- Input-gradient dimensions.
- Numerical gradient agreement.
- Finite computations.

[View dense.py](dense.py)

---

## 5. network.py

### Research Origin

Days 2–6 — Multilayer Neural Network Development.

### Purpose

Implements the principal multilayer NumPy neural network.

The network combines dense layers into a complete computational model.

### Principal Model Class

NeuralNetwork

### Principal Responsibilities

- Construct multilayer neural networks.
- Preserve network architecture.
- Perform forward propagation.
- Perform manual backward propagation.
- Manage trainable parameters.
- Count model parameters.
- Preserve model state.
- Restore compatible model states.

### Confirmed Interfaces Used in Day 10

| Interface | Purpose |
|---|---|
| NeuralNetwork.from_state_dict(...) | Restore a model from its serialized state |
| model.forward(...) | Perform forward propagation |
| model.parameter_count() | Return the trainable parameter count |
| model.architecture | Access the network architecture |

Consult the implementation for the complete constructor signature, return values and training interfaces.

### Multilayer Forward Propagation

$$
A^{[0]}=X
$$

$$
Z^{[l]}=A^{[l-1]}W^{[l]}+b^{[l]}
$$

$$
A^{[l]}=f^{[l]}(Z^{[l]})
$$

### Principal MNIST Architecture

    784 → 128 → 64 → 10

### Parameter Accounting

| Layer | Parameters |
|---|---:|
| Input to hidden layer 1 | 100,480 |
| Hidden layer 1 to hidden layer 2 | 8,256 |
| Hidden layer 2 to output | 650 |
| Total | 109,386 |

### Model Usage

The principal network implementation supports the Day 7 full-dataset MNIST classification model.

It also provides a foundation for subsequent regularization and independent verification research.

### Verification Considerations

- Architecture consistency.
- Parameter accounting.
- Forward propagation correctness.
- Backpropagation correctness.
- Model state restoration.
- Prediction consistency.

[View network.py](network.py)

---

## 6. losses.py

### Research Origin

Day 3 — Loss Functions and Numerical Gradient Checking.

### Purpose

Implements objective functions used to evaluate neural network predictions.

Loss functions quantify discrepancies between model predictions and target values.

### Principal Loss Functions

The research investigates:

- Mean squared error.
- Binary cross-entropy.
- Categorical cross-entropy.
- Analytical loss gradients.
- Numerically stable logit-based calculations.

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

### Logit-Based Cross-Entropy

A stable multiclass cross-entropy formulation uses log-sum-exp.

For one sample:

$$
L=
\log\left(\sum_j e^{z_j}\right)
-\sum_j y_jz_j
$$

The log-sum-exp operation can be stabilized by subtracting the maximum logit.

### Confirmed Interface Used in Day 10

    categorical_cross_entropy_with_logits

This function is supplied to the historical multiclass evaluation workflow.

The source file defines its exact arguments and return structure.

### Verification Considerations

- Correct reference loss values.
- Finite outputs.
- Numerical stability.
- Analytical derivative correctness.
- Finite-difference agreement.
- Consistent batch reduction.

### Research Evidence

- [Day 3 Experiments](../experiments/loss_functions_and_gradient_checking/)
- [Day 3 Notebook](../notebooks/03_loss_functions_and_numerical_gradient_checking.ipynb)

[View losses.py](losses.py)

---

## 7. gradient_check.py

### Research Origin

Days 3–4 — Numerical Gradient Verification.

### Purpose

Provides numerical methods for investigating analytical gradient correctness.

Gradient checking is particularly important because the primary NumPy implementation does not rely on automatic differentiation.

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

### Absolute Error

$$
E_{\text{absolute}}
=
|g_{\text{analytical}}-g_{\text{numerical}}|
$$

### Relative Error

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

### Principal Responsibilities

- Perturb selected parameters.
- Calculate numerical derivatives.
- Compare numerical and analytical gradients.
- Quantify gradient discrepancies.
- Support verification of backward computations.

### Numerical Considerations

A perturbation that is too small can introduce floating-point cancellation.

A perturbation that is too large can reduce derivative approximation accuracy.

Nondifferentiable activation points can also complicate numerical comparisons.

### Research Applications

Gradient verification supports investigations of:

- Loss derivatives.
- Dense layer gradients.
- Manual backpropagation.
- L2 regularization.
- Independent reference agreement.

### Limitations

Numerical gradient agreement provides evidence supporting the tested computations.

It does not establish correctness for every possible input or parameter configuration.

[View gradient_check.py](gradient_check.py)

---

## 8. optimizers.py

### Research Origin

Day 5 — Gradient Descent and Optimization Algorithms.

### Purpose

Implements gradient-based parameter update algorithms.

The optimizer transforms calculated gradients into changes to trainable neural network parameters.

### Principal Responsibilities

- Update model parameters.
- Support configurable learning rates.
- Preserve optimizer-specific state.
- Support momentum-based optimization.
- Support adaptive optimization.
- Support Adam.
- Enable checkpoint restoration.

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

The exact scaling convention is defined by the implementation.

### Adam Optimization

First-moment estimate:

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t
$$

Second-moment estimate:

$$
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2
$$

Bias correction:

$$
\hat{m}_t=\frac{m_t}{1-\beta_1^t}
$$

$$
\hat{v}_t=\frac{v_t}{1-\beta_2^t}
$$

Parameter update:

$$
\theta_t=
\theta_{t-1}
-\eta
\frac{\hat{m}_t}
{\sqrt{\hat{v}_t}+\epsilon}
$$

### Confirmed Optimizer Class

    Adam

The Day 10 historical restoration workflow constructs the optimizer using:

```python
from optimizers import Adam

optimizer = Adam(
    learning_rate=0.001
)
```

The example learning rate is illustrative.

Historical checkpoint restoration must use the learning rate recorded in the corresponding checkpoint metadata.

### Optimizer State

Adam typically preserves:

- First-moment estimates.
- Second-moment estimates.
- Update counters.
- Learning rate.
- Beta coefficients.
- Numerical stabilization constants.

### Verification

Day 5 investigates optimizer equations using controlled reference updates.

Day 9 independently compares the custom Adam implementation against PyTorch Adam.

### Research Evidence

- [Optimizer Equation Verification](../experiments/gradient_descent_and_optimization/optimizer_equation_verification.csv)
- [Day 9 Adam Comparison](../experiments/pytorch_comparison_and_error_analysis/day09_adam_update_comparison.csv)

[View optimizers.py](optimizers.py)

---

## 9. gradient_clipping.py

### Research Origin

Day 5 — Gradient Descent and Optimization Algorithms.

### Purpose

Provides gradient magnitude control through gradient clipping.

Large gradients can produce excessively large parameter updates and unstable optimization.

### Global Gradient Norm

For a collection of gradient arrays:

$$
\|g\|_2=
\sqrt{\sum_i g_i^2}
$$

### Global Norm Clipping

If the global norm exceeds the configured threshold c:

$$
g_{\text{clipped}}
=
g\frac{c}{\|g\|_2}
$$

Otherwise, the gradient is preserved.

A practical implementation may include numerical stabilization in the scaling calculation.

### Principal Responsibilities

- Calculate gradient norms.
- Compare gradient magnitudes with a configured threshold.
- Scale gradients when required.
- Preserve gradient array dimensions.
- Support stable optimization.

### Verification Considerations

- Correct global norm calculation.
- Preservation of gradients below the threshold.
- Correct scaling above the threshold.
- Finite gradient values.
- Independent PyTorch comparison.

### Day 9 Reference Experiment

The independent gradient clipping investigation compares the custom implementation against PyTorch.

A separately documented tolerance accommodates differences in numerical stabilization.

### Research Evidence

[Gradient Clipping Comparison](../experiments/pytorch_comparison_and_error_analysis/day09_gradient_clipping_comparison.csv)

[View gradient_clipping.py](gradient_clipping.py)

---

## 10. training.py

### Research Origin

Day 6 — Complete Trainable Multilayer Neural Network.

### Purpose

Integrates neural network components into a reusable end-to-end training workflow.

### Principal Responsibilities

- Organize mini-batch training.
- Perform repeated forward propagation.
- Calculate training losses.
- Perform manual backpropagation.
- Apply optimizer updates.
- Monitor validation performance.
- Preserve training history.
- Support early stopping.
- Support checkpoint selection.

### Training Workflow

    Initialize model
           |
           v
    Prepare training mini-batch
           |
           v
    Forward propagation
           |
           v
    Calculate loss
           |
           v
    Backpropagation
           |
           v
    Gradient clipping
           |
           v
    Optimizer update
           |
           v
    Repeat for remaining batches
           |
           v
    Evaluate validation partition
           |
           v
    Update checkpoint and stopping state

### Mini-Batch Training

For N training samples and batch size B:

$$
U=
\left\lceil
\frac{N}{B}
\right\rceil
$$

Where U represents the number of optimizer updates per epoch when the final incomplete batch is retained.

### Early Stopping

Early stopping monitors validation performance.

Training may terminate when validation loss fails to improve sufficiently over the configured patience interval.

The precise improvement threshold and stopping convention are defined by the source implementation.

### Training History

Training records may include:

- Epoch.
- Training loss.
- Validation loss.
- Training accuracy.
- Validation accuracy.
- Learning rate.
- Checkpoint status.
- Training duration.

### Verification Considerations

- Correct sample accounting.
- Finite training losses.
- Finite validation losses.
- Early stopping behaviour.
- Best-checkpoint restoration.
- Controlled training reproducibility.

### Research Evidence

- [Day 6 Experiments](../experiments/complete_trainable_neural_network/)
- [Day 6 Integrity Audit](../experiments/complete_trainable_neural_network/day06_final_integrity_audit.csv)

[View training.py](training.py)

---

## 11. checkpointing.py

### Research Origin

Day 6 — Complete Trainable Multilayer Neural Network.

### Purpose

Provides persistent model and optimizer state preservation.

Checkpointing allows trained models to be restored without automatically repeating the complete training process.

### Principal Responsibilities

- Preserve model state.
- Preserve optimizer state.
- Preserve experimental metadata.
- Restore compatible model checkpoints.
- Support historical evaluation.
- Support interrupted training recovery where sufficient state is preserved.

### Checkpoint Components

| Component | Purpose |
|---|---|
| Model state | Architecture and trainable parameters |
| Optimizer state | Information required for optimizer restoration |
| Metadata | Experimental configuration and training context |
| Dataset fingerprint | Historical dataset identity |
| Split fingerprint | Historical partition identity |
| Epoch information | Training progress |

Not every historical parameter file necessarily contains all these fields.

### Confirmed Interface

    load_checkpoint

The Day 10 notebook uses the following restoration pattern:

```python
model, optimizer, metadata = load_checkpoint(
    checkpoint_path,
    model_class,
    optimizer
)
```

The model class and optimizer must correspond to the checkpoint being restored.

### Model Classes Used in Historical Restoration

| Research Day | Model Class |
|---|---|
| Day 7 | NeuralNetwork |
| Day 8 | RegularizedNetwork |

### Inference Versus Training Restoration

Inference restoration primarily requires the trained model state.

Resuming training may additionally require:

- Optimizer state.
- Completed epoch.
- Random-number generator state.
- Historical training data.
- Batch ordering.
- Early stopping state.

Restoring model parameters alone is not necessarily sufficient to reproduce the complete training trajectory.

### Verification Considerations

- Checkpoint readability.
- Architecture consistency.
- Parameter identity.
- Optimizer state restoration.
- Prediction consistency.
- Historical dataset compatibility.

### Research Evidence

- [Model Documentation](../models/README.md)
- [Day 10 Notebook](../notebooks/10_final_reproducibility_audit_and_application.ipynb)

[View checkpointing.py](checkpointing.py)

---

## 12. evaluation.py

### Research Origin

Day 7 — MNIST Handwritten Digit Classification.

### Purpose

Provides multiclass neural network evaluation and classification metrics.

### Principal Responsibilities

- Calculate prediction probabilities.
- Support batch inference.
- Evaluate multiclass classification.
- Calculate aggregate performance metrics.
- Calculate per-class performance metrics.
- Construct confusion matrices.
- Support historical model comparison.

### Confirmed Interfaces

| Interface | Purpose |
|---|---|
| predict_probabilities | Generate model prediction probabilities |
| evaluate_multiclass | Evaluate a multiclass model using a supplied loss function |
| multiclass_metrics | Calculate summary metrics, per-class metrics and confusion matrix |

### Prediction Probabilities

The Day 10 notebook uses:

```python
probabilities = predict_probabilities(
    model,
    X_test,
    batch_size=512
)
```

The resulting probability matrix contains one row per evaluated sample and one column per class.

### Predicted Classes

```python
predictions = probabilities.argmax(
    axis=1
)
```

### Multiclass Metrics

The Day 10 notebook uses:

```python
summary, per_class_metrics, matrix = (
    multiclass_metrics(
        y_test,
        predictions,
        10
    )
)
```

### Multiclass Evaluation

The historical original network is evaluated using:

```python
metrics = evaluate_multiclass(
    model,
    X_test,
    Y_test,
    categorical_cross_entropy_with_logits
)
```

### Classification Accuracy

$$
\text{Accuracy}
=
\frac{\text{Correct predictions}}
{\text{Total predictions}}
$$

### Precision

$$
\text{Precision}
=
\frac{TP}{TP+FP}
$$

### Recall

$$
\text{Recall}
=
\frac{TP}{TP+FN}
$$

### F1 Score

$$
F_1=
2\frac{
\text{Precision}\times\text{Recall}
}{
\text{Precision}+\text{Recall}
}
$$

### Macro F1

$$
F_{1,\text{macro}}
=
\frac{1}{K}
\sum_{k=1}^{K}F_{1,k}
$$

### Confusion Matrix

For MNIST, the confusion matrix contains ten rows and ten columns.

Rows represent actual digit classes.

Columns represent predicted digit classes.

### Verification Considerations

- Correct prediction dimensions.
- Finite probabilities.
- Probability normalization.
- Valid predicted class indices.
- Correct sample accounting.
- Confusion matrix consistency.
- Per-class support accounting.

[View evaluation.py](evaluation.py)

---

## 13. mnist_inference.py

### Research Origin

Day 7 — MNIST Handwritten Digit Classification.

### Purpose

Provides reusable inference functionality for MNIST-compatible digit inputs.

### Principal Responsibilities

- Prepare MNIST-compatible input representations.
- Support individual digit inference.
- Calculate model predictions.
- Interpret output class probabilities.
- Support qualitative classification demonstrations.

### MNIST Input Representation

| Property | Value |
|---|---|
| Image dimensions | 28 × 28 |
| Channels | 1 |
| Input features | 784 |
| Original pixel range | 0–255 |
| Normalized pixel range | 0–1 |
| Output classes | 10 |

### Normalization

$$
x_{\text{normalized}}
=
\frac{x}{255}
$$

### Predicted Class

$$
\hat{y}=\arg\max_k p_k
$$

### Prediction Confidence

$$
C=\max_k p_k
$$

Confidence is the largest predicted class probability.

It is not a guarantee that the prediction is correct.

### Relationship to Day 10

The Day 7 inference module supports MNIST-compatible inference.

Day 10 extends the project with dedicated uploaded-image preprocessing and verified application model restoration.

### Research Evidence

- [Day 7 Experiments](../experiments/mnist_handwritten_digit_classification/)
- [Dataset Documentation](../data/README.md)

[View mnist_inference.py](mnist_inference.py)

---

## 14. regularization.py

### Research Origin

Day 8 — Hyperparameter Tuning and Regularization.

### Purpose

Implements mathematical regularization operations used to investigate neural network generalization.

### Principal Responsibilities

- Calculate L2 weight penalties.
- Calculate regularization gradients.
- Implement inverted dropout.
- Support training-specific activation masking.
- Support consistent inference behaviour.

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

### Regularized Weight Gradient

$$
\nabla_WL_{\text{total}}
=
\nabla_WL_{\text{data}}
+\lambda W
$$

Bias parameters are excluded from the implemented L2 penalty.

### Inverted Dropout

During training:

$$
\tilde{a}
=
\frac{m\odot a}{1-p}
$$

Where:

- p is the dropout probability.
- m is a Bernoulli mask.
- a is the original activation.

The scaling preserves the expected activation magnitude.

### Dropout During Inference

Dropout is disabled during validation and inference.

This supports deterministic model predictions for fixed parameters and inputs.

### Backward Dropout Computation

The same mask used during forward propagation must be applied consistently during the corresponding backward computation.

### Verification Considerations

- Correct L2 penalty.
- Correct L2 gradient.
- Zero-regularization behaviour.
- Dropout output dimensions.
- Expected activation scaling.
- Backward mask consistency.
- Deterministic inference.

### Research Evidence

- [L2 Unit Tests](../experiments/hyperparameter_tuning_and_regularization/day08_l2_unit_tests.csv)
- [Dropout Unit Tests](../experiments/hyperparameter_tuning_and_regularization/day08_dropout_unit_tests.csv)
- [Regularized Gradient Verification](../experiments/hyperparameter_tuning_and_regularization/day08_regularized_gradient_verification.csv)

[View regularization.py](regularization.py)

---

## 15. regularized_network.py

### Research Origin

Day 8 — Hyperparameter Tuning and Regularization.

### Purpose

Provides a regularization-capable multilayer NumPy neural network.

### Principal Model Class

    RegularizedNetwork

### Principal Responsibilities

- Construct configurable neural network architectures.
- Support L2 regularization.
- Support inverted dropout.
- Distinguish training and inference behaviour.
- Calculate regularized parameter gradients.
- Preserve model architecture and trainable parameters.
- Support checkpoint restoration.

### Investigated Architectures

| Architecture | Trainable Parameters |
|---|---:|
| 784–128–64–10 | 109,386 |
| 784–64–32–10 | 52,650 |
| 784–128–10 | 101,770 |

### Regularization Configurations

The Day 8 research investigates:

- Baseline without regularization.
- L2 coefficient of 0.0001.
- L2 coefficient of 0.001.
- Dropout rate of 0.2.
- Dropout rate of 0.4.
- Combined L2 and dropout.

### Confirmed Restoration Interface

    RegularizedNetwork.from_state_dict(...)

The final application restoration engine uses this interface when the selected model originated from Day 8.

### Parameter Accounting

L2 regularization and dropout do not introduce additional trainable parameters.

The trainable parameter count is determined by the underlying network architecture.

### Verification Considerations

- Architecture consistency.
- Parameter accounting.
- Regularized gradient correctness.
- Training and inference behaviour.
- Model state restoration.
- Prediction consistency.

### Research Evidence

- [Day 8 Experiments](../experiments/hyperparameter_tuning_and_regularization/)
- [Selected Day 8 Model](../models/day08_selected_model_checkpoint.json)

[View regularized_network.py](regularized_network.py)

---

## 16. regularized_training.py

### Research Origin

Day 8 — Hyperparameter Tuning and Regularization.

### Purpose

Provides training and evaluation functionality for regularization-capable neural networks.

### Principal Responsibilities

- Train regularization-capable models.
- Apply regularization-aware gradient computations.
- Monitor training and validation performance.
- Support hyperparameter experiments.
- Support validation-based checkpoint selection.
- Evaluate restored regularized models.

### Confirmed Evaluation Interface

    evaluate

The Day 10 historical restoration workflow uses:

```python
from regularized_training import evaluate

metrics = evaluate(
    model,
    X_validation,
    Y_validation
)
```

The returned metrics are used in historical candidate comparison.

### Hyperparameter Research

The Day 8 workflow investigates twelve configurations.

| Experimental Factor | Investigated Settings |
|---|---|
| Learning rate | 0.0003, 0.001, 0.003 |
| Batch size | 64, 128, 256 |
| Architecture | Baseline, narrow, shallow |
| L2 coefficient | 0.0, 0.0001, 0.001 |
| Dropout rate | 0.0, 0.2, 0.4 |

The configurations are controlled individual modifications and selected combinations rather than a complete factorial search.

### Model Selection

The selected configuration is determined using validation performance.

The official test partition is not used directly for hyperparameter ranking.

### Generalization Gap

$$
G=
A_{\text{training}}-
A_{\text{validation}}
$$

A smaller generalization gap should be interpreted alongside absolute validation performance.

### Verification Considerations

- Finite training losses.
- Finite validation losses.
- Correct regularization behaviour.
- Deterministic evaluation.
- Checkpoint restoration.
- Consistent model selection.

### Research Evidence

- [Hyperparameter Results](../experiments/hyperparameter_tuning_and_regularization/day08_hyperparameter_results.csv)
- [Selected Hyperparameters](../experiments/hyperparameter_tuning_and_regularization/day08_selected_hyperparameters.json)

[View regularized_training.py](regularized_training.py)

---

## 17. pytorch_reference.py

### Research Origin

Day 9 — Independent PyTorch Comparison and Error Analysis.

### Purpose

Provides an independent reference implementation for investigating the numerical correctness of the NumPy neural network.

PyTorch is used for verification rather than as the principal learning implementation.

### Principal Responsibilities

- Construct equivalent reference neural networks.
- Support parameter transfer.
- Compare forward computations.
- Compare analytical gradients with automatic differentiation.
- Investigate optimizer agreement.
- Support independent numerical experiments.

### Parameter Orientation

NumPy dense layers use:

$$
Z=XW+b
$$

PyTorch linear layers use:

$$
Z=XW_{\text{PyTorch}}^T+b
$$

Equivalent parameter transfer requires:

$$
W_{\text{PyTorch}}=W_{\text{NumPy}}^T
$$

### Controlled Comparison Conditions

| Property | Configuration |
|---|---|
| Architecture | 784–128–64–10 |
| Parameters | 109,386 |
| Initial parameters | Identical |
| Training samples | 10,000 |
| Validation samples | 5,000 |
| Official test samples | 10,000 |
| Numerical precision | Float64 |
| Batch size | 128 |
| Training epochs | 5 |
| Optimizer | Adam |
| Updates per implementation | 395 |

### Numerical Verification Tolerances

| Tolerance | Value |
|---|---:|
| Absolute tolerance | 1e-9 |
| Relative tolerance | 1e-7 |

The principal element-wise comparison criterion is:

$$
|a-b|
\leq
\text{atol}+\text{rtol}|b|
$$

Separate tolerances are documented for operations with different numerical stabilization behaviour.

### Independent Verification Experiments

The Day 9 research includes:

- Initial parameter identity.
- Forward propagation comparison.
- Softmax probability comparison.
- Cross-entropy comparison.
- Manual gradient comparison.
- 80 randomized gradient comparisons.
- L2 regularization comparison.
- Fixed-mask dropout comparison.
- 20 Adam update comparisons.
- Gradient clipping comparison.
- Controlled training comparison.
- Classification agreement.
- Numerical precision analysis.
- Computational performance benchmarking.

### Research Visualizations

![Forward Propagation Comparison](../figures/day09_forward_comparison.png)

![Gradient Comparison](../figures/day09_gradient_comparison.png)

![Adam Update Comparison](../figures/day09_adam_update_comparison.png)

### Dependency Consideration

PyTorch is required for the independent reference experiments.

It is not required for the final NumPy inference application.

### Research Evidence

- [Day 9 Experiments](../experiments/pytorch_comparison_and_error_analysis/)
- [Day 9 Notebook](../notebooks/09_pytorch_comparison_and_error_analysis.ipynb)
- [Framework Test Metrics](../experiments/pytorch_comparison_and_error_analysis/day09_framework_test_metrics.csv)

[View pytorch_reference.py](pytorch_reference.py)

---

## 18. image_preprocessing.py

### Research Origin

Day 10 — Final Reproducibility Audit and Application.

### Purpose

Converts uploaded handwritten digit images into MNIST-compatible grayscale representations.

### Dependencies

- Python io module.
- NumPy.
- Pillow.

### Configuration Constants

| Constant | Value |
|---|---:|
| MAX_UPLOAD_BYTES | 5,242,880 bytes |
| MAX_IMAGE_PIXELS | 16,000,000 pixels |

The maximum upload size corresponds to 5 MiB.

### Public Functions

| Function | Responsibility |
|---|---|
| load_uploaded_image(content) | Validate and decode uploaded image bytes |
| prepare_uploaded_digit(image, polarity="auto") | Transform an uploaded image into a 28 × 28 digit representation |
| prepare_mnist_digit(image) | Validate an existing MNIST-compatible image |

### load_uploaded_image

#### Input

A bytes or bytearray object containing an encoded PNG or JPEG image.

#### Processing

- Validate the input object type.
- Reject empty uploads.
- Enforce the maximum upload size.
- Decode the image using Pillow.
- Verify the supported image format.
- Enforce the maximum image pixel count.
- Correct EXIF orientation.
- Composite supported alpha-channel images onto a white background.
- Convert the image into grayscale.

#### Output

A grayscale Pillow image.

#### Error Handling

Invalid or unsupported inputs may raise ValueError.

### prepare_uploaded_digit

#### Input

A Pillow image containing one handwritten digit.

#### Supported Polarity Settings

| Setting | Meaning |
|---|---|
| auto | Estimate the background polarity |
| dark_on_light | Dark digit on a light background |
| light_on_dark | Light digit on a dark background |

#### Processing Pipeline

    Grayscale image
           |
           v
    Limit working image dimensions
           |
           v
    Estimate border background intensity
           |
           v
    Correct image polarity
           |
           v
    Check image contrast
           |
           v
    Detect foreground pixels
           |
           v
    Crop foreground region
           |
           v
    Resize proportionally
           |
           v
    Center digit on 28 × 28 canvas

#### Foreground Processing

The implementation estimates the background using the median intensity of image-border pixels.

The automatic polarity mode inverts images whose estimated background intensity exceeds 127.

The foreground threshold is based on the larger of:

- A fixed intensity threshold of 30.
- Fifteen percent of the maximum pixel intensity.

Images with insufficient visible contrast or foreground content are rejected.

The cropped digit is proportionally resized to fit within a 20 × 20 region.

It is then centered on a black 28 × 28 canvas.

#### Output

A NumPy array with:

| Property | Value |
|---|---|
| Shape | (28, 28) |
| Data type | uint8 |
| Pixel range | 0–255 |

### prepare_mnist_digit

Validates an existing MNIST-compatible image without applying the uploaded-image cropping and resizing pipeline.

The function checks:

- Expected 28 × 28 dimensions.
- Finite pixel values.
- Valid pixel range.

The result is returned as a uint8 NumPy array.

### Usage Example

```python
import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path("src").resolve())
)

from image_preprocessing import (
    load_uploaded_image,
    prepare_uploaded_digit
)

content = Path("digit.png").read_bytes()

image = load_uploaded_image(
    content
)

processed = prepare_uploaded_digit(
    image,
    polarity="auto"
)

print("Shape:", processed.shape)
print("Data type:", processed.dtype)
```

Replace digit.png with an existing PNG or JPEG image.

### Verification

The Day 10 research includes five preprocessing checks and ten invalid-input checks.

### Research Visualization

![Application Preprocessing](../figures/day10_application_preprocessing_pipeline.png)

### Research Evidence

- [Preprocessing Tests](../experiments/final_reproducibility_audit_and_application/day10_image_preprocessing_tests.csv)
- [Invalid Input Tests](../experiments/final_reproducibility_audit_and_application/day10_invalid_application_input_tests.csv)

[View image_preprocessing.py](image_preprocessing.py)

---

## 19. application_inference.py

### Research Origin

Day 10 — Final Reproducibility Audit and Application.

### Purpose

Provides verified restoration of the final application model and standalone handwritten digit inference.

### Principal Dependencies

- NumPy.
- Python JSON module.
- Python Hashlib module.
- Python Pathlib module.
- network.py.
- regularized_network.py.
- image_preprocessing.py.

### Public Functions

| Function | Responsibility |
|---|---|
| load_application_model(checkpoint_path, configuration_path) | Verify and restore the selected application model |
| classify_digit(model, image) | Generate a digit prediction and class probabilities |

### load_application_model

#### Inputs

- Path to the final JSON model checkpoint.
- Path to the corresponding application configuration.

#### Model Restoration Procedure

1. Read the application configuration.
2. Read the model checkpoint bytes.
3. Calculate the checkpoint SHA-256 fingerprint.
4. Compare the calculated fingerprint with the recorded fingerprint.
5. Decode the JSON checkpoint.
6. Determine the configured model implementation type.
7. Restore the corresponding model class.
8. Verify the restored architecture.
9. Verify the trainable parameter count.
10. Return the restored model and configuration.

### Supported Model Types

| Configuration Value | Model Class |
|---|---|
| original | NeuralNetwork |
| regularized | RegularizedNetwork |

### Restoration Output

The function returns:

    (model, configuration)

### Checkpoint Integrity

The application rejects a model checkpoint whose calculated SHA-256 fingerprint does not match the recorded configuration value.

The original fingerprint must not be changed merely to bypass verification.

### classify_digit

#### Inputs

- A compatible restored neural network.
- A prepared 28 × 28 digit image.

#### Processing

1. Validate the MNIST-compatible image.
2. Convert pixels to Float64.
3. Flatten the image into 784 input features.
4. Normalize pixels by dividing by 255.
5. Perform NumPy forward propagation.
6. Obtain ten class probabilities.
7. Verify the probability dimensions.
8. Verify finite probability values.
9. Verify the probability range.
10. Verify approximate probability normalization.
11. Select the class with the highest probability.

#### Output

The function returns a dictionary containing:

| Key | Description |
|---|---|
| predicted_digit | Predicted integer digit from 0 to 9 |
| confidence | Maximum predicted class probability |
| probabilities | List containing ten class probabilities |

### Conceptual Output Structure

```text
{
    "predicted_digit": integer,
    "confidence": float,
    "probabilities": list of 10 floats
}
```

This illustrates the output structure rather than a measured prediction.

### Model Restoration Example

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

model, configuration = (
    load_application_model(
        ROOT / "models" /
        "day10_application_model.json",

        ROOT / "application" /
        "application_config.json"
    )
)

print(
    "Selected research day:",
    configuration["selected_research_day"]
)

print(
    "Architecture:",
    model.architecture
)

print(
    "Parameters:",
    model.parameter_count()
)
```

### Verification

The final research investigates:

- Checkpoint fingerprint rejection.
- Architecture consistency.
- Parameter accounting.
- Probability agreement across 256 restored test samples.
- Individual inference consistency across 100 samples.
- Transformed-image inference.
- Standalone execution.
- Application startup.

### Research Evidence

- [Model Restoration Verification](../experiments/final_reproducibility_audit_and_application/day10_application_model_restoration.csv)
- [Individual Inference Verification](../experiments/final_reproducibility_audit_and_application/day10_individual_inference_verification.csv)
- [Fingerprint Rejection Test](../experiments/final_reproducibility_audit_and_application/day10_model_fingerprint_rejection_test.csv)

[View application_inference.py](application_inference.py)

---

# Mathematical Foundations

## Artificial Neuron

An artificial neuron calculates:

$$
z=\sum_{i=1}^{n}w_ix_i+b
$$

The activation output is:

$$
a=f(z)
$$

## Dense Layer

For a batch of inputs:

$$
Z=XW+b
$$

$$
A=f(Z)
$$

## Multilayer Neural Network

For layer l:

$$
Z^{[l]}=
A^{[l-1]}W^{[l]}+b^{[l]}
$$

$$
A^{[l]}=f^{[l]}(Z^{[l]})
$$

## Softmax and Cross-Entropy Gradient

For a batch of N samples, when categorical cross-entropy is averaged across the batch:

$$
\frac{\partial L}{\partial Z}
=
\frac{P-Y}{N}
$$

Where:

- P contains predicted class probabilities.
- Y contains target class distributions.
- N is the batch size.

The implementation must avoid applying batch averaging twice.

## Manual Backpropagation

The chain rule propagates gradients backward through the network.

$$
dW^{[l]}
=
(A^{[l-1]})^TdZ^{[l]}
$$

$$
db^{[l]}
=
\sum_i dZ_i^{[l]}
$$

$$
dA^{[l-1]}
=
dZ^{[l]}(W^{[l]})^T
$$

## Gradient-Based Learning

The basic gradient descent update is:

$$
\theta_{t+1}
=
\theta_t-\eta\nabla_\theta L
$$

These mathematical operations form the foundation of the reusable source implementation.

---

# Neural Network Architecture

## Principal MNIST Architecture

    Input image
    28 × 28 grayscale
            |
            v
    Flattened input
    784 features
            |
            v
    Dense layer
    128 neurons
    ReLU
            |
            v
    Dense layer
    64 neurons
    ReLU
            |
            v
    Dense output layer
    10 neurons
            |
            v
    Softmax probabilities
            |
            v
    Predicted digit

## Parameter Dimensions

| Layer | Weight Shape | Bias Width |
|---|---|---:|
| Dense layer 1 | 784 × 128 | 128 |
| Dense layer 2 | 128 × 64 | 64 |
| Output layer | 64 × 10 | 10 |

## Parameter Accounting

$$
P=
\sum_{l=1}^{L}
(n_{l-1}n_l+n_l)
$$

For the principal architecture:

$$
P=
(784\times128+128)
+
(128\times64+64)
+
(64\times10+10)
$$

$$
P=109386
$$

## Alternative Architectures

| Architecture | Parameters |
|---|---:|
| 784–128–64–10 | 109,386 |
| 784–64–32–10 | 52,650 |
| 784–128–10 | 101,770 |

The final application architecture depends on the selected historical checkpoint.

Consult:

[Application Configuration](../application/application_config.json)

---

# Training Pipeline

## Training Responsibilities

| Stage | Relevant Modules |
|---|---|
| Parameter initialization | initialization.py |
| Forward propagation | dense.py, network.py |
| Activation functions | activations.py |
| Loss computation | losses.py |
| Backward propagation | activation_backward.py, dense.py, network.py |
| Gradient verification | gradient_check.py |
| Gradient clipping | gradient_clipping.py |
| Parameter updates | optimizers.py |
| Epoch management | training.py |
| Validation evaluation | evaluation.py |
| Model preservation | checkpointing.py |

## Training Data Flow

    Training input matrix
              |
              v
    Forward propagation
              |
              v
    Predicted outputs
              |
              v
    Compare with targets
              |
              v
    Calculate loss
              |
              v
    Calculate output gradient
              |
              v
    Propagate gradients backward
              |
              v
    Calculate parameter gradients
              |
              v
    Apply gradient clipping
              |
              v
    Update model parameters

## Validation Data Flow

    Validation input
            |
            v
    Forward propagation
            |
            v
    Validation predictions
            |
            v
    Validation loss and metrics
            |
            v
    Checkpoint selection

Validation samples are excluded from gradient-based parameter updates.

## Training and Evaluation Separation

Training and evaluation serve different purposes.

Training updates model parameters.

Evaluation measures the behaviour of the current model without performing optimizer updates.

For regularization-capable networks, stochastic dropout is disabled during validation and inference.

---

# Regularization Pipeline

## Regularized Training

    Training input
           |
           v
    Dense transformation
           |
           v
    Hidden activation
           |
           v
    Inverted dropout
           |
           v
    Subsequent network layers
           |
           v
    Prediction loss
           |
           v
    Add L2 penalty
           |
           v
    Manual backpropagation
           |
           v
    Add L2 weight gradients
           |
           v
    Optimizer update

## Regularized Inference

    Input features
           |
           v
    Dense transformations
           |
           v
    Hidden activations
           |
           v
    Dropout disabled
           |
           v
    Output probabilities

L2 regularization affects the training objective and learned parameter values.

It does not require adding a weight penalty to the prediction probabilities during inference.

## Relevant Modules

- [regularization.py](regularization.py)
- [regularized_network.py](regularized_network.py)
- [regularized_training.py](regularized_training.py)

---

# Independent PyTorch Verification

## Verification Objective

The independent reference implementation investigates whether manually implemented NumPy computations agree with equivalent PyTorch computations.

## Comparison Pipeline

    Identical input samples
              |
              v
    Identical initial parameters
              |
       +------+------+
       |             |
       v             v
    NumPy         PyTorch
       |             |
       v             v
    Forward       Forward
    propagation   propagation
       |             |
       v             v
    Manual        Automatic
    gradients     differentiation
       |             |
       v             v
    Custom Adam   PyTorch Adam
       |             |
       +------+------+
              |
              v
    Numerical comparison

## Verification Scope

| Operation | Comparison |
|---|---|
| Initial parameters | Exact identity |
| Forward propagation | Logits and probabilities |
| Loss computation | Cross-entropy |
| Backpropagation | Parameter gradients |
| L2 regularization | Penalty and gradient agreement |
| Dropout | Fixed-mask forward and backward computations |
| Adam | Sequential parameter updates |
| Gradient clipping | Global norm clipping |
| Training | Controlled paired trajectories |
| Evaluation | Predictions and classification metrics |

## Research Interpretation

Numerical agreement provides evidence supporting the tested mathematical implementation.

Longer training trajectories may differ slightly because independent floating-point computations can accumulate numerical differences.

The verification does not establish universal correctness for every possible input, architecture or training configuration.

---

# Application Inference Pipeline

## Final Application Architecture

    Streamlit interface
             |
             v
    Uploaded image bytes
             |
             v
    image_preprocessing.py
             |
             v
    Validated grayscale image
             |
             v
    Prepared 28 × 28 digit
             |
             v
    application_inference.py
             |
             v
    Verified NumPy model
             |
             v
    Forward propagation
             |
             v
    Ten class probabilities
             |
             v
    Predicted digit and confidence

## Model Restoration Pipeline

    Application configuration
                |
                v
    Expected checkpoint fingerprint
                |
                v
    Read historical model checkpoint
                |
                v
    Calculate SHA-256 fingerprint
                |
                v
    Verify fingerprint agreement
                |
                v
    Select compatible model class
                |
                v
    Restore model parameters
                |
                v
    Verify architecture
                |
                v
    Verify parameter count
                |
                v
    Model ready for inference

## Required Application Assets

    NeuralNetwork-FromScratch/
    |
    |-- application/
    |   |-- app.py
    |   `-- application_config.json
    |
    |-- models/
    |   `-- day10_application_model.json
    |
    |-- src/
    |   `-- Reusable Python modules
    |
    `-- requirements.txt

The final application restores a previously trained model.

No neural network training is performed during application execution.

---

# Installation and Dependencies

## Prerequisites

- Python compatible with the pinned project dependencies.
- pip.
- A supported desktop operating system.
- Sufficient available memory.
- CPU-based execution.

## Install Application Dependencies

Open a terminal in the repository root.

```bash
python -m venv .venv
```

### Windows

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Linux and macOS

```bash
.venv/bin/python -m pip install -r requirements.txt
```

## Principal Dependencies

| Library | Responsibility |
|---|---|
| NumPy | Neural network computations |
| Pandas | Structured experimental records and application presentation |
| Pillow | Image decoding and preprocessing |
| Streamlit | Application interface |

## Additional Research Dependencies

| Library | Responsibility |
|---|---|
| Matplotlib | Research visualizations |
| PyTorch | Independent reference verification |
| Tabulate | Structured notebook reporting |
| Threadpoolctl | Numerical thread configuration |

Additional research dependencies can be installed using:

```bash
python -m pip install matplotlib tabulate threadpoolctl
```

For Day 9 reference experiments:

```bash
python -m pip install torch
```

Use the appropriate virtual environment's Python executable when installing dependencies locally.

The final application does not require PyTorch.

## Dependency Version Records

Application dependency versions are preserved in:

[requirements.txt](../requirements.txt)

Execution-specific research package versions are preserved in the corresponding environment inventories.

---

# Programmatic Usage

The following examples assume execution from the repository root.

## Example 1 — Configure Source Imports

```python
import sys
from pathlib import Path

ROOT = Path.cwd()

SOURCE_DIR = ROOT / "src"

assert SOURCE_DIR.is_dir(), (
    "Run this example from the repository root."
)

sys.path.insert(
    0,
    str(SOURCE_DIR)
)
```

This makes the source modules available without requiring a separate package installation.

## Example 2 — Inspect Module Interfaces

The following example uses Python introspection to inspect the actual implementation interfaces.

```python
import inspect

from network import NeuralNetwork
from regularized_network import RegularizedNetwork
from optimizers import Adam

print(
    "NeuralNetwork:",
    inspect.signature(NeuralNetwork)
)

print(
    "RegularizedNetwork:",
    inspect.signature(RegularizedNetwork)
)

print(
    "Adam:",
    inspect.signature(Adam)
)
```

This is useful when working with historical implementations whose constructor arguments may differ.

## Example 3 — Count Network Parameters

```python
def count_parameters(architecture):

    if len(architecture) < 2:

        raise ValueError(
            "Architecture requires at least two layers."
        )

    if any(
        width <= 0
        for width in architecture
    ):

        raise ValueError(
            "Layer widths must be positive."
        )

    return sum(
        input_width * output_width + output_width

        for input_width, output_width in zip(
            architecture[:-1],
            architecture[1:]
        )
    )


architecture = [784, 128, 64, 10]

parameters = count_parameters(
    architecture
)

assert parameters == 109386

print(
    "Trainable parameters:",
    parameters
)
```

Expected output:

    Trainable parameters: 109386

## Example 4 — Restore the Final Model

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

model, configuration = (
    load_application_model(
        ROOT / "models" /
        "day10_application_model.json",

        ROOT / "application" /
        "application_config.json"
    )
)

print(
    "Model architecture:",
    model.architecture
)

print(
    "Parameter count:",
    model.parameter_count()
)

print(
    "Model origin:",
    configuration["selected_research_day"]
)
```

## Example 5 — Classify an Uploaded Handwritten Digit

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

image_bytes = Path(
    "digit.png"
).read_bytes()

image = load_uploaded_image(
    image_bytes
)

processed = prepare_uploaded_digit(
    image,
    polarity="auto"
)

result = classify_digit(
    model,
    processed
)

print(
    "Predicted digit:",
    result["predicted_digit"]
)

print(
    "Confidence:",
    f"{result['confidence']:.2%}"
)

print("\nClass probabilities:")

for digit, probability in enumerate(
    result["probabilities"]
):

    print(
        f"{digit}: {probability:.6f}"
    )
```

Replace digit.png with the path to an existing handwritten digit image.

## Example 6 — Verify Prediction Output

After executing the preceding inference example:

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

assert np.isclose(
    result["confidence"],
    probabilities.max()
)

print("Prediction structure: VERIFIED")
```

These checks establish numerical output consistency.

They do not establish that the predicted digit is correct.

## Example 7 — Visualize a Prepared Digit

Install Matplotlib if required.

After executing the uploaded-image inference example:

```python
import matplotlib.pyplot as plt

plt.figure(figsize=(4, 4))

plt.imshow(
    processed,
    cmap="gray",
    vmin=0,
    vmax=255
)

plt.title(
    f"Predicted digit: "
    f"{result['predicted_digit']}"
)

plt.axis("off")

plt.show()
```

## Example 8 — Visualize Class Probabilities

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(
    figsize=(9, 5)
)

ax.bar(
    range(10),
    result["probabilities"]
)

ax.set_xticks(
    range(10)
)

ax.set_ylim(
    0,
    1.05
)

ax.set_xlabel(
    "Digit class"
)

ax.set_ylabel(
    "Predicted probability"
)

ax.set_title(
    "Neural Network Prediction"
)

plt.show()
```

## Example 9 — Evaluate Prepared MNIST Samples

This example assumes that the original MNIST archive has already been downloaded and verified using the dataset documentation.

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
    load_application_model
)

from evaluation import (
    predict_probabilities,
    multiclass_metrics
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
    ROOT / "mnist.npz",
    allow_pickle=False
) as dataset:

    images = dataset["x_test"]
    labels = dataset["y_test"]

X_test = (
    images.reshape(len(images), 784)
    .astype(np.float64)
    / 255.0
)

probabilities = predict_probabilities(
    model,
    X_test,
    batch_size=512
)

predictions = probabilities.argmax(
    axis=1
)

summary, per_class_metrics, matrix = (
    multiclass_metrics(
        labels,
        predictions,
        10
    )
)

assert len(predictions) == 10000

assert matrix.sum() == 10000

print("Evaluation summary:")

for key, value in summary.items():

    print(
        f"{key}: {value}"
    )
```

For historical reproduction, the dataset fingerprint must match the recorded provenance.

[Dataset Documentation](../data/README.md)

---

# Model Restoration

## Final Application Restoration

The final application uses:

    models/day10_application_model.json

Together with:

    application/application_config.json

The application configuration identifies the correct model implementation and expected checkpoint fingerprint.

## Historical Day 7 Restoration

The Day 7 checkpoint uses the principal NeuralNetwork implementation.

The historical optimizer learning rate is recovered from the checkpoint metadata.

## Historical Day 8 Restoration

The Day 8 checkpoint uses the RegularizedNetwork implementation.

Its configuration includes the selected historical hyperparameters.

## Historical Restoration Example

The following example follows the Day 10 checkpoint restoration pattern.

```python
import sys
import json
from pathlib import Path

ROOT = Path.cwd()

sys.path.insert(
    0,
    str(ROOT / "src")
)

from network import NeuralNetwork
from regularized_network import RegularizedNetwork
from optimizers import Adam
from checkpointing import load_checkpoint

research_day = 7

model_files = {
    7: "day07_mnist_best_checkpoint.json",
    8: "day08_selected_model_checkpoint.json"
}

if research_day not in model_files:

    raise ValueError(
        "Select Day 7 or Day 8."
    )

checkpoint_path = (
    ROOT /
    "models" /
    model_files[research_day]
)

payload = json.loads(
    checkpoint_path.read_text(
        encoding="utf-8"
    )
)

metadata = payload["metadata"]

if research_day == 7:

    model_class = NeuralNetwork

    learning_rate = metadata[
        "configuration"
    ]["learning_rate"]

else:

    model_class = RegularizedNetwork

    learning_rate = metadata[
        "settings"
    ]["learning_rate"]

model, optimizer, metadata = (
    load_checkpoint(
        checkpoint_path,
        model_class,
        Adam(
            learning_rate=learning_rate
        )
    )
)

print(
    "Restored research day:",
    research_day
)

print(
    "Architecture:",
    model.architecture
)

print(
    "Trainable parameters:",
    model.parameter_count()
)
```

This example assumes the original historical checkpoint schemas remain unchanged.

Historical checkpoint fingerprints should be verified against their original artifact manifests before restoration.

For complete historical metric reproduction, the original dataset and split fingerprints must also be verified.

[Model Documentation](../models/README.md)

---

# Numerical Stability

## Stable Activation Functions

Activation calculations involving exponentials can overflow when input magnitudes become large.

Numerically stable implementations reduce unnecessary exponential overflow.

## Stable Softmax

Subtracting the maximum logit preserves the mathematical softmax result while improving numerical stability.

$$
\operatorname{softmax}(z)
=
\operatorname{softmax}(z-c)
$$

For any shared scalar c applied to all logits in a sample.

## Stable Cross-Entropy

Cross-entropy calculations must account for the numerical behaviour of logarithms near zero.

Logit-based formulations can avoid unnecessary intermediate probability underflow.

## Optimizer Stabilization

Adam includes a small numerical stabilization constant in its denominator.

This reduces the risk of division by zero.

## Gradient Clipping

Gradient clipping limits excessively large gradient magnitudes.

It does not guarantee successful convergence or eliminate all numerical problems.

## Float64 Precision

The principal numerical verification experiments use Float64.

This provides greater numerical precision than Float32 but requires more memory per parameter.

## Floating-Point Comparison

Independent numerical computations should generally be compared using documented tolerances rather than requiring exact equality.

A common comparison criterion is:

$$
|a-b|
\leq
\text{atol}+\text{rtol}|b|
$$

The Day 9 and Day 10 principal tolerances are:

- Absolute tolerance: 1e-9.
- Relative tolerance: 1e-7.

Operation-specific tolerances are documented separately where necessary.

## Finite Value Verification

Numerical outputs can be checked using:

```python
import numpy as np

assert np.isfinite(values).all()
```

Here, values represents the numerical array being investigated.

Nonfinite results should be investigated rather than silently replaced with arbitrary values.

---

# Testing and Verification

## Verification Strategy

The project uses multiple forms of verification.

| Verification Type | Purpose |
|---|---|
| Mathematical reference tests | Compare against known calculations |
| Numerical gradient checks | Investigate analytical derivatives |
| Shape verification | Confirm expected array dimensions |
| Parameter accounting | Verify model parameter counts |
| Optimizer equation tests | Investigate parameter update correctness |
| Early stopping tests | Verify stopping behaviour |
| Checkpoint restoration tests | Verify recovered model behaviour |
| Dataset verification | Preserve historical input identity |
| Independent PyTorch comparison | Investigate numerical agreement |
| Application input tests | Verify invalid input rejection |
| Standalone execution | Verify operation outside notebook state |
| SHA-256 verification | Establish historical file identity |

## Historical Verification Inventory

| Research Day | Verification Evidence |
|---|---|
| Day 1 | Mathematical calculations and elementary neuron computations |
| Day 2 | Activation and forward propagation verification |
| Day 3 | Loss and numerical gradient verification |
| Day 4 | Manual backpropagation verification |
| Day 5 | 29 integrity checks and 56 verified artifact hashes |
| Day 6 | Training, early stopping and checkpoint verification |
| Day 7 | 41 integrity checks and 63 verified artifact hashes |
| Day 8 | Regularization, tuning and checkpoint verification |
| Day 9 | Independent framework verification and 73 verified artifact hashes |
| Day 10 | Final source recovery, model restoration and application verification |

Reported completion counts should be interpreted alongside the original execution-generated audit records.

## Day 10 Application Verification

| Verification | Scope |
|---|---:|
| Historical source modules | 17 |
| New application modules | 2 |
| Total reusable source modules | 19 |
| Restored candidate models | 2 |
| Restored probability comparison | 256 samples |
| Image preprocessing checks | 5 |
| Invalid input checks | 10 |
| Individual inference consistency | 100 samples |
| Transformed-image inference | 10 samples |
| Inference timing trials | 30 |
| Final automated integrity checks | 33 |
| Final artifact hashes | 69 |

## Source Syntax Verification

The following example verifies Python syntax for all nineteen expected source modules.

Run it from the repository root.

```python
from pathlib import Path

SOURCE_DIR = Path("src")

expected_modules = [
    "activations.py",
    "activation_backward.py",
    "initialization.py",
    "dense.py",
    "network.py",
    "losses.py",
    "gradient_check.py",
    "optimizers.py",
    "gradient_clipping.py",
    "training.py",
    "checkpointing.py",
    "evaluation.py",
    "mnist_inference.py",
    "regularization.py",
    "regularized_network.py",
    "regularized_training.py",
    "pytorch_reference.py",
    "image_preprocessing.py",
    "application_inference.py"
]

assert len(expected_modules) == 19

assert len(set(expected_modules)) == 19

for filename in expected_modules:

    path = SOURCE_DIR / filename

    assert path.is_file(), (
        f"Missing module: {filename}"
    )

    compile(
        path.read_text(
            encoding="utf-8"
        ),
        filename,
        "exec"
    )

    print(
        "Syntax verified:",
        filename
    )

print(
    "Verified source modules:",
    len(expected_modules)
)
```

Expected final count:

    Verified source modules: 19

Syntax verification does not execute the modules or establish numerical correctness.

## Application Import Verification

```python
import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path("src").resolve())
)

from image_preprocessing import (
    load_uploaded_image,
    prepare_uploaded_digit,
    prepare_mnist_digit
)

from application_inference import (
    load_application_model,
    classify_digit
)

print("Application imports: PASS")
```

## Synthetic Preprocessing Test

```python
import sys
from pathlib import Path

import numpy as np

from PIL import Image, ImageDraw, ImageOps

sys.path.insert(
    0,
    str(Path("src").resolve())
)

from image_preprocessing import (
    prepare_uploaded_digit
)

image = Image.new(
    "L",
    (120, 120),
    255
)

drawing = ImageDraw.Draw(image)

drawing.line(
    [(45, 20), (65, 20), (65, 100)],
    fill=0,
    width=10
)

processed = prepare_uploaded_digit(
    image
)

inverted = prepare_uploaded_digit(
    ImageOps.invert(image)
)

assert processed.shape == (28, 28)

assert processed.dtype == np.uint8

assert processed.max() > 0

assert np.array_equal(
    processed,
    inverted
)

print("Preprocessing verification: PASS")
```

## Invalid Input Verification

```python
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(
    0,
    str(Path("src").resolve())
)

from image_preprocessing import (
    load_uploaded_image,
    prepare_uploaded_digit
)

tests = [
    (
        "Empty upload",
        lambda: load_uploaded_image(b"")
    ),
    (
        "Invalid image bytes",
        lambda: load_uploaded_image(
            b"invalid image"
        )
    ),
    (
        "Blank white image",
        lambda: prepare_uploaded_digit(
            Image.new(
                "L",
                (100, 100),
                255
            )
        )
    ),
    (
        "Blank black image",
        lambda: prepare_uploaded_digit(
            Image.new(
                "L",
                (100, 100),
                0
            )
        )
    )
]

for name, function in tests:

    try:

        function()

    except ValueError:

        print(
            "Correctly rejected:",
            name
        )

    else:

        raise AssertionError(
            f"Invalid input accepted: {name}"
        )

print("Selected invalid input tests: PASS")
```

These examples reproduce selected verification procedures.

The original research notebooks contain the complete experimental test workflows.

---

# Source Code Integrity

## Historical Source Preservation

Later research milestones recover historical source implementations from previous research archives.

The final Day 10 workflow recovers seventeen historical Python modules from the verified Day 9 archive.

Their SHA-256 fingerprints are compared against the corresponding historical artifact manifest.

Two new modules are introduced:

- image_preprocessing.py
- application_inference.py

This produces a final inventory of nineteen reusable source modules.

## SHA-256 Fingerprinting

A SHA-256 fingerprint identifies file contents relative to a recorded reference.

```python
import hashlib
from pathlib import Path

path = Path(
    "src/network.py"
)

digest = hashlib.sha256(
    path.read_bytes()
).hexdigest()

print("Filename:", path.name)

print("SHA-256:", digest)
```

## Verify All Nineteen Published Source Modules

The following example verifies the final published source modules against the Day 10 source inventory.

```python
import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path.cwd()

SOURCE_DIR = ROOT / "src"

INVENTORY_PATH = (
    ROOT /
    "experiments" /
    "final_reproducibility_audit_and_application" /
    "day10_final_source_inventory.csv"
)

inventory = pd.read_csv(
    INVENTORY_PATH
)

assert len(inventory) == 19

assert inventory[
    "filename"
].is_unique

assert inventory[
    "sha256"
].str.fullmatch(
    r"[0-9a-fA-F]{64}"
).all()

records = []

for row in inventory.itertuples(
    index=False
):

    path = SOURCE_DIR / row.filename

    exists = path.is_file()

    actual_hash = (
        hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        if exists
        else ""
    )

    expected_hash = str(
        row.sha256
    ).lower()

    passed = bool(
        exists
        and actual_hash == expected_hash
    )

    records.append({
        "filename": row.filename,
        "exists": exists,
        "expected_sha256": expected_hash,
        "actual_sha256": actual_hash,
        "passed": passed
    })

verification = pd.DataFrame(
    records
)

print(
    verification[
        [
            "filename",
            "exists",
            "passed"
        ]
    ].to_string(index=False)
)

assert verification[
    "passed"
].all(), (
    "One or more source modules failed verification."
)

print(
    "Verified source modules:",
    len(verification)
)

print("Source integrity: PASS")
```

## Source Inventory

The authoritative final source inventory is preserved in:

[day10_final_source_inventory.csv](../experiments/final_reproducibility_audit_and_application/day10_final_source_inventory.csv)

## Historical Source Recovery

The historical recovery record is preserved in:

[day10_historical_source_recovery.csv](../experiments/final_reproducibility_audit_and_application/day10_historical_source_recovery.csv)

## Artifact Manifest

The complete final research artifact manifest is preserved in:

[artifact_integrity_manifest.csv](../experiments/final_reproducibility_audit_and_application/artifact_integrity_manifest.csv)

## Fingerprint Interpretation

Matching source fingerprints establish file identity relative to the recorded reference.

They do not independently establish:

- Universal implementation correctness.
- Absence of software defects.
- Scientific originality.
- Authenticity of an untrusted manifest.
- Security against every possible input.
- Production-grade reliability.

## Source Modification Policy

Historical source files should be preserved when exact research reproduction is required.

Intentional improvements should be documented through version control.

If a source module is modified, its fingerprint will normally change.

A changed fingerprint is not automatically evidence of corruption if the modification is intentional and documented.

However, historical fingerprints must not be overwritten merely to conceal changes.

---

# Troubleshooting

## ModuleNotFoundError

### Example

    ModuleNotFoundError: No module named 'network'

### Possible Cause

The source directory is not included in the Python import path.

### Resolution

Run the following from the repository root:

```python
import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path("src").resolve())
)
```

Verify that the required Python module exists.

## Missing Application Dependencies

### Possible Cause

The required packages are not installed in the active Python environment.

### Resolution

From the repository root, execute:

```bash
python -m pip install -r requirements.txt
```

Ensure that the same Python environment is used to install dependencies and run the application.

## Requirements File Not Found

### Possible Cause

The terminal is not opened in the repository root.

### Resolution

Navigate to the directory containing requirements.txt before installing dependencies.

## Python Syntax Error When Launching Streamlit

### Example

    SyntaxError: invalid syntax

### Possible Cause

A terminal command was pasted directly into a Python code cell.

### Resolution

Execute the following in a terminal:

```bash
python -m streamlit run application/app.py
```

For Google Colab, shell commands require the appropriate notebook shell syntax or subprocess execution.

The original Day 10 notebook includes an automated application startup test.

## Model Checkpoint Not Found

### Possible Cause

The final model file is missing or located in an unexpected directory.

### Resolution

Verify the existence of:

    models/day10_application_model.json

Also verify:

    application/application_config.json

## Model Checkpoint Fingerprint Mismatch

### Possible Cause

The checkpoint differs from the file identified by the application configuration.

### Resolution

- Recover the original verified checkpoint.
- Recover its corresponding application configuration.
- Compare the checkpoint against the historical artifact manifest.
- Investigate intentional or accidental file modifications.

Do not modify the recorded fingerprint merely to bypass verification.

## Model Architecture Mismatch

### Possible Cause

The checkpoint, configuration and source implementation are incompatible.

### Resolution

Restore the original compatible model checkpoint and source modules.

Verify the architecture recorded in application_config.json.

## Parameter Count Mismatch

### Possible Cause

The restored model architecture differs from the expected configuration.

### Resolution

Verify the checkpoint identity and corresponding model implementation.

## Incorrect Input Dimensions

### Possible Cause

The model received an image or feature array with incompatible dimensions.

### Resolution

For application inference, use a prepared 28 × 28 image.

For direct MNIST network evaluation, use a feature matrix containing 784 columns.

## Invalid Image Upload

### Possible Cause

The uploaded file is empty, unsupported, oversized or unreadable.

### Resolution

Use a valid PNG or JPEG image within the documented size limits.

## Blank Image Rejection

### Possible Cause

The preprocessing module cannot identify sufficient visible foreground content.

### Resolution

Use a clearly visible handwritten digit on a contrasting background.

## Incorrect Digit Prediction

### Possible Causes

- Unusual handwriting.
- Complex image background.
- Poor contrast.
- Incorrect polarity estimation.
- Image preprocessing limitations.
- Differences between uploaded images and MNIST.

### Resolution

- Crop the image closely around one digit.
- Use a plain background.
- Improve image contrast.
- Select the background polarity manually.
- Inspect the processed 28 × 28 image.

The model may still produce incorrect predictions.

## Nonfinite Numerical Values

### Possible Causes

- Numerical overflow.
- Invalid input values.
- Unstable learning rate.
- Incorrect gradient scaling.
- Incompatible parameter states.

### Resolution

Inspect the inputs, intermediate computations, loss values and gradients.

Do not replace invalid values merely to force verification checks to pass.

## Historical Source Fingerprint Mismatch

### Possible Causes

- Source modification.
- Incorrect historical version.
- Line-ending conversion.
- Encoding changes.
- Accidental file replacement.

### Resolution

Recover the original source file from the corresponding verified research archive.

Compare its fingerprint before making further changes.

## PyTorch Import Error

PyTorch is required for Day 9 independent reference experiments.

It is not required for the final NumPy application.

Install a compatible PyTorch version only when reproducing the reference experiments.

---

# Development Guidelines

## Preserve Mathematical Correctness

Changes to neural network operations should be supported by mathematical reasoning and appropriate verification.

## Preserve Numerical Stability

Changes involving exponentials, logarithms, gradient normalization or optimizer denominators should be investigated under relevant numerical conditions.

## Preserve Array Dimensions

New implementations should document:

- Expected input dimensions.
- Expected output dimensions.
- Parameter dimensions.
- Gradient dimensions.
- Broadcasting behaviour.

## Preserve Loss-Gradient Conventions

Batch averaging should be applied consistently.

Applying averaging in multiple stages can incorrectly scale gradients.

## Preserve Training and Inference Separation

Training-specific behaviour should not unintentionally affect inference.

In particular, dropout must be disabled during deterministic evaluation.

## Preserve Checkpoint Compatibility

Changes to model state serialization should be documented.

Historical checkpoint compatibility should be verified before replacing existing implementations.

## Add Verification Before Introducing Changes

Potential regression tests include:

- Known mathematical reference calculations.
- Numerical gradient checks.
- Parameter accounting.
- Optimizer equation comparisons.
- Model restoration tests.
- Prediction consistency tests.
- Invalid input rejection tests.

## Preserve Historical Evidence

Original research artifacts should remain available when introducing improvements.

New versions should be distinguishable from historical versions.

## Use Clear Version Control Messages

Example commit messages:

    Improve numerical stability of activation computations

    Add regression tests for dense layer gradients

    Extend checkpoint compatibility verification

    Improve uploaded digit preprocessing

    Add independent optimizer comparison tests

These examples describe potential future changes rather than completed work.

## Document New Public Interfaces

New reusable functions should document:

- Purpose.
- Input arguments.
- Expected dimensions.
- Return values.
- Exceptions.
- Numerical assumptions.
- Relevant verification procedures.

---

# Implementation Limitations

## Fully Connected Architecture

The principal neural network uses dense layers.

Spatial image structure is not explicitly modeled through convolutional operations.

## Limited Architecture Coverage

The completed research investigates a limited collection of network architectures.

It does not establish globally optimal neural network designs.

## Manual Differentiation

The implementation calculates analytical gradients explicitly.

Adding new layers or mathematical operations requires corresponding backward implementations and verification.

## Numerical Verification Scope

Agreement with finite differences and PyTorch supports correctness under the tested conditions.

It does not constitute a formal proof for every possible input.

## Float64 Memory Requirements

Float64 provides additional numerical precision but requires more memory than Float32.

The principal experiments do not establish comprehensive mixed-precision training behaviour.

## CPU-Based Implementation

The principal NumPy implementation is designed for CPU execution.

Dedicated GPU kernels are not implemented.

## Training Performance

The educational implementation prioritizes mathematical transparency and reusable research components.

It is not designed to outperform optimized production deep learning frameworks.

## Checkpoint Serialization

JSON provides a readable model representation but can require more disk space than binary serialization.

Checkpoint compatibility depends on the corresponding source implementation.

## Limited Hyperparameter Search

The Day 8 research investigates twelve configurations.

The implementation has not been exhaustively evaluated across all possible hyperparameter combinations.

## Limited Random Seed Coverage

The principal experiments use a fixed random seed.

Comprehensive multi-seed statistical robustness has not been established.

## Repeated Benchmark Evaluation

The official MNIST test partition is evaluated across multiple research milestones.

It should not be interpreted as a completely untouched final benchmark for the entire research programme.

## Uploaded Image Preprocessing

The application uses relatively simple foreground detection and background polarity estimation.

Complex backgrounds, shadows and unusual handwriting can reduce preprocessing quality.

## Restricted Classification Classes

The application recognizes digits from zero to nine.

It does not perform general optical character recognition or multi-digit recognition.

## Out-of-Distribution Detection

The classifier may assign a digit class to an unrelated image.

The application does not implement comprehensive out-of-distribution detection.

## Confidence Calibration

The maximum softmax probability is not necessarily a calibrated estimate of prediction correctness.

## Application Testing Coverage

The research verifies specific preprocessing, inference, restoration and startup behaviours.

It does not establish complete browser interaction coverage, security hardening or production deployment readiness.

## Source Interface Stability

The source modules were developed as part of a progressive educational research programme.

A formally versioned and stable public package API is not established.

---

# Future Development

## Mathematical Components

- Additional activation functions.
- Additional loss functions.
- Expanded numerical gradient verification.
- Higher-order derivative investigation.
- Improved numerical stability tests.

## Neural Network Components

- Convolutional layers from scratch.
- Pooling layers.
- Batch normalization.
- Residual connections.
- Additional parameter initialization strategies.
- Deeper configurable architectures.

## Optimization

- Learning rate scheduling.
- Additional optimizer implementations.
- Decoupled weight decay.
- Improved gradient diagnostics.
- Equal-update-budget comparisons.

## Training Infrastructure

- Expanded callback support.
- More comprehensive training recovery.
- Improved experiment configuration management.
- Multi-seed training.
- Automated hyperparameter search.
- Additional checkpoint formats.

## Numerical Precision

- Float32 training.
- Mixed-precision experiments.
- Quantized inference.
- Model compression.
- Memory profiling.

## Independent Verification

- Broader randomized numerical tests.
- Additional PyTorch architecture comparisons.
- Automated regression testing.
- Continuous integration.
- GPU reference benchmarking.

## Application Development

- Interactive digit drawing.
- Improved image segmentation.
- Center-of-mass digit alignment.
- Multi-digit recognition.
- Out-of-distribution input detection.
- Confidence calibration.
- Public application deployment.

## Software Engineering

- Formal Python package structure.
- Type annotations.
- Expanded docstrings.
- Dedicated unit-test directory.
- Automated linting.
- Versioned public interfaces.
- API documentation generation.

These are proposed extensions rather than completed research milestones.

---

# Related Project Documentation

| Documentation | Description |
|---|---|
| [Main Project README](../README.md) | Complete research project overview |
| [Dataset Documentation](../data/README.md) | Dataset provenance and experimental partitions |
| [Experimental Documentation](../experiments/README.md) | Research methodology and numerical evidence |
| [Research Figures](../figures/README.md) | Research visualization documentation |
| [Model Documentation](../models/README.md) | Model architectures, checkpoints and restoration |
| [Application Documentation](../application/README.md) | Installation, configuration and practical inference |
| [Research Notebooks](../notebooks/) | Original research execution and verification |

---

# References

## Neural Network Foundations

Goodfellow, I., Bengio, Y., and Courville, A. (2016).

Deep Learning.

MIT Press.

https://www.deeplearningbook.org/

## Neural Networks and Deep Learning

Nielsen, M. A.

Neural Networks and Deep Learning.

http://neuralnetworksanddeeplearning.com/

## Backpropagation

Rumelhart, D. E., Hinton, G. E., and Williams, R. J. (1986).

Learning representations by back-propagating errors.

Nature, 323, 533–536.

https://doi.org/10.1038/323533a0

## Xavier Initialization

Glorot, X., and Bengio, Y. (2010).

Understanding the difficulty of training deep feedforward neural networks.

https://proceedings.mlr.press/v9/glorot10a.html

## He Initialization

He, K., Zhang, X., Ren, S., and Sun, J. (2015).

Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification.

https://arxiv.org/abs/1502.01852

## Adam Optimization

Kingma, D. P., and Ba, J. (2015).

Adam: A Method for Stochastic Optimization.

https://arxiv.org/abs/1412.6980

## Dropout

Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., and Salakhutdinov, R. (2014).

Dropout: A Simple Way to Prevent Neural Networks from Overfitting.

Journal of Machine Learning Research, 15, 1929–1958.

https://jmlr.org/papers/v15/srivastava14a.html

## MNIST

LeCun, Y., Bottou, L., Bengio, Y., and Haffner, P. (1998).

Gradient-Based Learning Applied to Document Recognition.

Proceedings of the IEEE, 86(11), 2278–2324.

https://doi.org/10.1109/5.726791

## NumPy Documentation

https://numpy.org/doc/

## Python Documentation

https://docs.python.org/3/

## Python Hashlib Documentation

https://docs.python.org/3/library/hashlib.html

## Python Inspect Documentation

https://docs.python.org/3/library/inspect.html

## PyTorch Documentation

https://docs.pytorch.org/

## PyTorch Automatic Differentiation

https://docs.pytorch.org/docs/stable/autograd.html

## Pillow Documentation

https://pillow.readthedocs.io/

## Streamlit Documentation

https://docs.streamlit.io/

---

# Research Transparency

AI-assisted development and debugging were used during the research workflow.

The project preserves reusable source implementations, execution-generated experimental records, model checkpoints, numerical verification results and historical artifact manifests.

These records support transparent investigation of the implementation and its reported behaviour.

The project emphasizes mathematical understanding, controlled experimentation and reproducibility rather than unsupported claims of implementation superiority.

No state-of-the-art performance claim is made.

---

# Author

**Darma**

Independent AI learner and aspiring artificial intelligence researcher.

## Research Interests

- Artificial intelligence.
- Machine learning.
- Deep learning.
- Neural network mathematics.
- Numerical optimization.
- Scientific computing.
- Computer vision.
- Natural language processing.
- Software engineering.
- Reproducible artificial intelligence research.

## Research Portfolio

NeuralNetwork-FromScratch forms part of an independent artificial intelligence learning and research portfolio.

The project complements HausaBridge, a Hausa–English machine translation research project investigating low-resource natural language processing.

Together, these projects investigate mathematical foundations, machine learning implementation, experimental verification and practical artificial intelligence applications.

---

# License

See the repository's [LICENSE](../LICENSE) file for applicable project licensing terms.

Third-party software libraries, datasets and referenced research materials remain subject to their respective licenses and usage conditions.

---

# Source Development Status

**Completed — Days 1–10**

The completed source implementation includes:

- Activation functions.
- Activation derivatives.
- Parameter initialization.
- Fully connected neural network layers.
- Multilayer forward propagation.
- Loss functions.
- Numerical gradient checking.
- Manual backpropagation.
- Gradient-based optimization.
- Gradient clipping.
- Mini-batch training.
- Early stopping.
- Persistent checkpointing.
- Multiclass evaluation.
- MNIST inference.
- L2 regularization.
- Inverted dropout.
- Regularized neural network training.
- Independent PyTorch verification.
- Uploaded-image preprocessing.
- Verified application model restoration.
- Standalone NumPy inference.

## Final Source Inventory

| Component | Count |
|---|---:|
| Historical reusable source modules | 17 |
| New Day 10 application modules | 2 |
| Total reusable Python modules | 19 |
| Completed research milestones | 10 |

The final source inventory and corresponding research artifacts provide the authoritative implementation verification records.

---

# Final Research Statement

NeuralNetwork-FromScratch demonstrates the progressive development of artificial neural networks through mathematical implementation, modular software engineering, controlled experimentation and independent numerical verification.

The source implementation exposes the fundamental computational mechanisms responsible for neural network learning rather than relying exclusively on high-level deep learning abstractions.

The completed nineteen-module architecture supports neural network training, optimization, evaluation, regularization, checkpoint restoration and practical handwritten digit recognition.

The project provides an educational foundation for more advanced investigations into deep learning architectures, numerical optimization, computer vision and reproducible artificial intelligence.

---

**NeuralNetwork-FromScratch**

*Mathematical understanding. Implementation from first principles. Independent verification. Reproducible artificial intelligence.*

**Researcher: Darma**
