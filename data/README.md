
# Dataset Documentation

## NeuralNetwork-FromScratch — Days 1–10

![Dataset](https://img.shields.io/badge/Dataset-MNIST-blue)
![Samples](https://img.shields.io/badge/MNIST-70%2C000%20Images-success)
![Classes](https://img.shields.io/badge/Classes-10-orange)
![Reproducibility](https://img.shields.io/badge/Reproducibility-SHA256-blue)
![Research](https://img.shields.io/badge/Research-Days%201--10-success)

## Overview

This directory contains dataset documentation, synthetic classification data, dataset provenance records, reproducible split manifests and controlled experimental subset indices used throughout the NeuralNetwork-FromScratch research programme.

The project progresses from small mathematical examples and synthetic classification problems to large-scale handwritten digit classification using the MNIST benchmark dataset.

Dataset management emphasizes:

- Reproducibility.
- Dataset provenance.
- Transparent preprocessing.
- Controlled experimental conditions.
- Training and validation separation.
- Prevention of data leakage.
- Consistent evaluation methodology.
- Dataset fingerprint verification.
- Documented research limitations.

The original MNIST image archive is not duplicated in this repository. Instead, the project preserves the information necessary to obtain and verify the experimental dataset.

---

## Table of Contents

- [Directory Structure](#directory-structure)
- [Dataset Research Roadmap](#dataset-research-roadmap)
- [Synthetic Datasets](#synthetic-datasets)
- [MNIST Dataset](#mnist-dataset)
- [Dataset Acquisition](#dataset-acquisition)
- [Dataset Provenance](#dataset-provenance)
- [Image Preprocessing](#image-preprocessing)
- [Experimental Data Splits](#experimental-data-splits)
- [Class Distribution](#class-distribution)
- [Controlled Experimental Subsets](#controlled-experimental-subsets)
- [Dataset Manifest Documentation](#dataset-manifest-documentation)
- [Data Leakage Prevention](#data-leakage-prevention)
- [Dataset Integrity Verification](#dataset-integrity-verification)
- [Reconstructing the Dataset](#reconstructing-the-dataset)
- [Application Input Data](#application-input-data)
- [Research Visualizations](#research-visualizations)
- [Dataset Limitations](#dataset-limitations)
- [Ethical Considerations](#ethical-considerations)
- [Future Dataset Research](#future-dataset-research)
- [References](#references)
- [Author](#author)

---

## Directory Structure

    data/
    |
    |-- synthetic_xor_day06.csv
    |
    |-- mnist/
    |   |-- day07_dataset_provenance.json
    |   |-- day07_mnist_split_manifest.csv
    |   |-- day07_dataset_inventory.csv
    |   |-- day07_class_distribution.csv
    |   |
    |   |-- day08_tuning_subset_manifest.csv
    |   |-- day08_dataset_provenance.json
    |   |
    |   |-- day09_comparison_subset_manifest.csv
    |   |-- day09_dataset_provenance.json
    |   |
    |   |-- day10_dataset_provenance.json
    |   `-- day10_recovered_mnist_split_manifest.csv
    |
    `-- README.md

Additional dataset-related experimental artifacts are preserved in the corresponding research directories under [experiments](../experiments/).

### Principal Dataset Files

| File | Purpose |
|---|---|
| synthetic_xor_day06.csv | Synthetic nonlinear classification dataset |
| day07_dataset_provenance.json | Original MNIST acquisition and fingerprint information |
| day07_mnist_split_manifest.csv | Original experimental dataset partition indices |
| day07_dataset_inventory.csv | Official MNIST dataset structure and sample inventory |
| day07_class_distribution.csv | Experimental class distribution records |
| day08_tuning_subset_manifest.csv | Balanced hyperparameter tuning subset |
| day08_dataset_provenance.json | Recovered dataset and split provenance |
| day09_comparison_subset_manifest.csv | Controlled NumPy–PyTorch comparison subset |
| day09_dataset_provenance.json | Dataset, split and comparison subset provenance |
| day10_dataset_provenance.json | Final application dataset provenance |
| day10_recovered_mnist_split_manifest.csv | Final recovered historical dataset partition manifest |

---

## Dataset Research Roadmap

| Day | Dataset or Input | Research Purpose |
|---|---|---|
| 1 | Small mathematical examples and synthetic inputs | Artificial neuron and perceptron foundations |
| 2 | Controlled numerical input matrices | Activation functions and forward propagation |
| 3 | Synthetic predictions and target values | Loss functions and numerical gradient verification |
| 4 | Controlled neural network inputs | Manual backpropagation |
| 5 | Synthetic classification examples | Optimization and convergence experiments |
| 6 | Synthetic nonlinear classification dataset | Complete trainable neural network |
| 7 | MNIST | Full handwritten digit classification |
| 8 | MNIST and balanced training subset | Hyperparameter tuning and regularization |
| 9 | Identical MNIST comparison subset | Independent NumPy–PyTorch verification |
| 10 | Restored MNIST partitions and uploaded images | Historical reproducibility and application verification |

### Day 1 — Mathematical Foundations

The first research milestone used small numerical examples to investigate:

- Scalar operations.
- Vector operations.
- Matrix multiplication.
- Dot products.
- Weighted sums.
- Bias terms.
- Artificial neuron outputs.
- Elementary classification behaviour.

These examples were designed to establish mathematical understanding rather than benchmark predictive performance.

[Day 1 Notebook](../notebooks/01_mathematical_foundations_and_artificial_neurons.ipynb)

### Day 2 — Activation Functions and Forward Propagation

Controlled numerical inputs were used to investigate activation functions and multilayer neural network computations.

The experiments examined:

- Activation outputs.
- Activation derivatives.
- Input and output dimensions.
- Dense layer transformations.
- Parameter initialization.
- Intermediate neural network representations.

The numerical examples are preserved in the corresponding notebook and experimental artifacts.

[Day 2 Notebook](../notebooks/02_activation_functions_and_forward_propagation.ipynb)

### Day 3 — Loss Functions and Gradient Checking

Synthetic predictions, target values and controlled numerical inputs were used to investigate loss functions.

These examples supported:

- Mean squared error investigation.
- Binary cross-entropy investigation.
- Categorical cross-entropy investigation.
- Analytical derivative calculations.
- Numerical finite-difference gradient checking.

The purpose was mathematical verification rather than dataset-scale model training.

[Day 3 Notebook](../notebooks/03_loss_functions_and_numerical_gradient_checking.ipynb)

### Day 4 — Backpropagation

Controlled input matrices and target values were used to investigate manual backpropagation.

The experiments examined how gradients propagate through multiple neural network layers.

Numerical gradient comparisons provided independent evidence supporting the implemented backward computations.

[Day 4 Notebook](../notebooks/04_backpropagation_from_first_principles.ipynb)

### Day 5 — Optimization

Synthetic classification examples were used to investigate gradient-based optimization algorithms.

The research examined:

- Parameter updates.
- Optimizer behaviour.
- Training convergence.
- Learning rate sensitivity.
- Gradient clipping.
- Model restoration.

Controlled inputs allowed optimization behaviour to be investigated without requiring large-scale image datasets.

[Day 5 Notebook](../notebooks/05_gradient_descent_and_optimization_algorithms.ipynb)

### Day 6 — Synthetic Nonlinear Classification

Day 6 introduced a complete synthetic classification dataset for end-to-end neural network training.

The dataset supported:

- Independent training, validation and test partitions.
- Mini-batch optimization.
- Early stopping.
- Checkpoint restoration.
- Classification evaluation.
- Controlled reproducibility experiments.

[Day 6 Dataset](synthetic_xor_day06.csv)

[Day 6 Notebook](../notebooks/06_complete_trainable_multilayer_neural_network.ipynb)

### Day 7 — MNIST Classification

Day 7 introduced the MNIST handwritten digit benchmark.

The research established:

- Dataset acquisition.
- SHA-256 fingerprinting.
- Image normalization.
- Experimental split construction.
- Class distribution analysis.
- Exact image overlap investigation.
- Full-dataset neural network training.
- Official test evaluation.

The Day 7 dataset and split fingerprints form the foundation for all subsequent MNIST research.

[Day 7 Notebook](../notebooks/07_mnist_handwritten_digit_classification.ipynb)

### Day 8 — Hyperparameter Tuning and Regularization

Day 8 recovered the original Day 7 MNIST dataset and experimental split indices.

A balanced 10,000-image subset was selected exclusively from the historical training partition.

The subset supported twelve controlled hyperparameter experiments.

After validation-based configuration selection, the selected network was trained using the full 55,000-image training partition.

[Day 8 Notebook](../notebooks/08_hyperparameter_tuning_and_regularization.ipynb)

### Day 9 — Independent PyTorch Comparison

Day 9 reused the exact Day 8 balanced training subset.

Both the NumPy implementation and PyTorch reference used identical:

- Training images.
- Training labels.
- Validation samples.
- Official test samples.
- Input normalization.
- Initial parameters.
- Batch ordering.
- Numerical precision.

This controlled dataset methodology reduces confounding factors when comparing the two implementations.

[Day 9 Notebook](../notebooks/09_pytorch_comparison_and_error_analysis.ipynb)

### Day 10 — Final Reproducibility and Application

Day 10 recovered the original MNIST dataset and historical split manifests.

The dataset was used to:

- Restore historical models.
- Reproduce historical benchmark metrics.
- Compare candidate validation performance.
- Select the final application model.
- Verify individual digit inference.
- Investigate transformed-image uploads.
- Benchmark application inference.

No additional full MNIST training run was required.

[Day 10 Notebook](../notebooks/10_final_reproducibility_audit_and_application.ipynb)

---

## Synthetic Datasets

### Day 6 Synthetic XOR Classification Dataset

The Day 6 dataset represents a synthetic nonlinear classification problem inspired by the XOR relationship.

The purpose is to investigate whether a multilayer neural network can learn nonlinear decision boundaries.

A single linear classifier cannot perfectly represent the classical XOR relationship.

Multilayer networks with nonlinear activation functions can represent more complex classification boundaries.

### Dataset Size

| Partition | Samples | Percentage |
|---|---:|---:|
| Training | 600 | 66.67% |
| Validation | 150 | 16.67% |
| Test | 150 | 16.67% |
| Total | 900 | 100% |

### Dataset Characteristics

- Artificially generated numerical inputs.
- Binary classification targets.
- Nonlinear classification structure.
- Independent experimental partitions.
- Controlled random generation.
- Reproducible experimental methodology.

The exact dataset columns, generated values and partition assignments are preserved in the exported CSV and Day 6 experimental artifacts.

### Research Applications

The synthetic dataset supports:

- End-to-end training verification.
- Decision boundary investigation.
- Optimization analysis.
- Early stopping.
- Validation-based checkpoint selection.
- Model restoration.
- Classification metric evaluation.
- Controlled reproducibility testing.

### Dataset File

[synthetic_xor_day06.csv](synthetic_xor_day06.csv)

### Experimental Evidence

[Day 6 Experiments](../experiments/complete_trainable_neural_network/)

Synthetic classification results should not be interpreted as evidence of equivalent performance on real-world datasets.

---

## MNIST Dataset

### Dataset Overview

MNIST is a widely used benchmark dataset for handwritten digit recognition.

It contains grayscale images representing handwritten digits from zero to nine.

The dataset provides a standardized classification problem suitable for investigating machine learning algorithms and neural network implementations.

### Dataset Specifications

| Property | Value |
|---|---|
| Dataset name | MNIST |
| Task | Handwritten digit classification |
| Official training samples | 60,000 |
| Official test samples | 10,000 |
| Total samples | 70,000 |
| Image width | 28 pixels |
| Image height | 28 pixels |
| Image channels | 1 |
| Image representation | Grayscale |
| Input features | 784 |
| Number of classes | 10 |
| Digit labels | 0–9 |
| Original pixel range | 0–255 |
| Normalized pixel range | 0–1 |
| Original image data type | uint8 |
| Principal computational precision | Float64 |

### MNIST Sample Images

![MNIST Handwritten Digit Samples](../figures/day07_mnist_sample_images.png)

### Classification Task

Given an input image containing a handwritten digit, the neural network estimates a probability distribution over ten possible classes.

The predicted class corresponds to the class with the largest output probability.

The task is single-digit multiclass classification rather than general optical character recognition.

---

## Dataset Acquisition

### Dataset Source

The experimental MNIST archive was obtained from:

https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz

The archive contains four principal NumPy arrays.

| Array | Shape | Description |
|---|---|---|
| x_train | (60000, 28, 28) | Official training images |
| y_train | (60000,) | Official training labels |
| x_test | (10000, 28, 28) | Official test images |
| y_test | (10000,) | Official test labels |

### Download and Storage

The original notebook workflow stores the downloaded archive in persistent Google Drive storage.

    NeuralNetwork-FromScratch/
    |
    `-- datasets/
        `-- MNIST/
            `-- mnist.npz

The raw archive is not included in the GitHub repository.

This avoids unnecessary dataset duplication while retaining reproducibility through provenance records and dataset fingerprints.

### Acquisition Verification

The original dataset acquisition workflow verifies:

- Archive availability.
- ZIP archive readability.
- Required NumPy array members.
- Expected image dimensions.
- Expected sample counts.
- Image data types.
- Valid digit labels.
- SHA-256 fingerprint generation.

Subsequent research milestones compare the recovered archive against the recorded dataset fingerprint.

---

## Dataset Provenance

Dataset provenance documents the origin and identity of the experimental data.

The Day 7 provenance record establishes the initial reference for subsequent MNIST experiments.

The provenance records may include:

- Dataset name.
- Source URL.
- Archive filename.
- Archive size.
- Archive readability.
- Dataset SHA-256 fingerprint.
- Dataset split SHA-256 fingerprint.
- Experimental subset fingerprint.
- Historical recovery information.

### Provenance Records

| Research Day | Provenance File |
|---|---|
| Day 7 | [day07_dataset_provenance.json](mnist/day07_dataset_provenance.json) |
| Day 8 | [day08_dataset_provenance.json](mnist/day08_dataset_provenance.json) |
| Day 9 | [day09_dataset_provenance.json](mnist/day09_dataset_provenance.json) |
| Day 10 | [day10_dataset_provenance.json](mnist/day10_dataset_provenance.json) |

### Provenance Continuity

    Day 7 — Original MNIST acquisition
                  |
                  v
    Day 8 — Dataset and split recovery
                  |
                  v
    Day 9 — Identical comparison subset
                  |
                  v
    Day 10 — Final historical recovery

The historical dataset fingerprint is preserved throughout these milestones.

A matching SHA-256 fingerprint establishes that the recovered dataset archive matches the originally recorded experimental archive.

It does not independently establish the authenticity of the upstream publisher or validate every dataset annotation.

---

## Image Preprocessing

The principal MNIST experiments use a consistent preprocessing methodology.

### Step 1 — Load Original Images

Original images are represented as unsigned eight-bit grayscale pixel arrays.

Each image contains 28 rows and 28 columns.

### Step 2 — Flatten Image Arrays

Each image is reshaped into a one-dimensional vector.

$$
28 \times 28 = 784
$$

For a batch of N images, the resulting input matrix has shape:

    (N, 784)

### Step 3 — Convert Numerical Precision

The principal NumPy experiments convert image features into Float64 values.

Float64 precision is also used during the controlled Day 9 framework comparison.

### Step 4 — Normalize Pixel Values

Original pixel values range from 0 to 255.

Normalization is performed using:

$$
x_{\text{normalized}} = \frac{x}{255}
$$

This transforms the original pixel range into the interval from zero to one.

### Step 5 — Encode Classification Labels

Digit labels are represented as integer class identifiers.

For categorical cross-entropy training, labels are converted into one-hot vectors.

For example, digit 3 is represented as:

    [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]

The resulting target matrix has shape:

    (N, 10)

### Preprocessing Summary

| Stage | Input | Output |
|---|---|---|
| Image loading | MNIST archive | Grayscale image arrays |
| Flattening | 28 × 28 image | 784 features |
| Type conversion | uint8 | Float64 |
| Normalization | 0–255 | 0–1 |
| Label encoding | Integer digit | One-hot vector |

The same normalization methodology is used across the principal MNIST training and evaluation experiments.

---

## Experimental Data Splits

### Official MNIST Partitions

The original MNIST dataset contains two official partitions.

| Official Partition | Samples |
|---|---:|
| Training | 60,000 |
| Test | 10,000 |
| Total | 70,000 |

The official test partition is preserved separately from the official training partition.

### Project-Specific Partitions

The official training partition was divided into a training subset and validation subset.

| Experimental Partition | Samples | Purpose |
|---|---:|---|
| Training | 55,000 | Model parameter optimization |
| Validation | 5,000 | Model selection and early stopping |
| Official test | 10,000 | Benchmark evaluation |
| Total | 70,000 | Complete MNIST dataset |

### Partition Diagram

    MNIST — 70,000 images
    |
    |-- Official training — 60,000
    |   |
    |   |-- Experimental training — 55,000
    |   |
    |   `-- Validation — 5,000
    |
    `-- Official test — 10,000

### Training Partition

The training partition is used for:

- Forward propagation during training.
- Loss computation.
- Manual backpropagation.
- Gradient-based parameter updates.
- Regularization experiments.
- Full-dataset model training.

### Validation Partition

The validation partition is used for:

- Monitoring generalization.
- Early stopping.
- Best-checkpoint selection.
- Hyperparameter ranking.
- Final application model selection.

Validation samples are excluded from gradient-based parameter updates.

### Official Test Partition

The official test partition is used for:

- Benchmark classification accuracy.
- Test cross-entropy.
- Precision and recall.
- F1 scores.
- Confusion matrices.
- Classification error analysis.
- Prediction agreement.
- Historical metric reproduction.

The official test partition is excluded from training and explicit hyperparameter selection.

Repeated test evaluation across research milestones is documented as a limitation.

### Split Manifest

The original experimental partition assignments are preserved in:

[day07_mnist_split_manifest.csv](mnist/day07_mnist_split_manifest.csv)

Subsequent research milestones recover the original split manifest rather than generating new random partitions.

---

## Class Distribution

MNIST contains ten handwritten digit classes.

The original official training partition is not perfectly balanced.

### Official MNIST Class Distribution

| Digit | Official Training | Official Test |
|---|---:|---:|
| 0 | 5,923 | 980 |
| 1 | 6,742 | 1,135 |
| 2 | 5,958 | 1,032 |
| 3 | 6,131 | 1,010 |
| 4 | 5,842 | 982 |
| 5 | 5,421 | 892 |
| 6 | 5,918 | 958 |
| 7 | 6,265 | 1,028 |
| 8 | 5,851 | 974 |
| 9 | 5,949 | 1,009 |
| Total | 60,000 | 10,000 |

These are the standard MNIST class counts. The exported dataset inventory and class distribution artifacts provide the execution-specific evidence.

### Validation Class Distribution

The project uses a balanced validation partition containing 500 samples from each digit class.

| Digit | Validation Samples |
|---|---:|
| 0 | 500 |
| 1 | 500 |
| 2 | 500 |
| 3 | 500 |
| 4 | 500 |
| 5 | 500 |
| 6 | 500 |
| 7 | 500 |
| 8 | 500 |
| 9 | 500 |
| Total | 5,000 |

### Derived Training Distribution

Subtracting the balanced validation samples from the official training class counts produces the following expected training distribution.

| Digit | Training Samples |
|---|---:|
| 0 | 5,423 |
| 1 | 6,242 |
| 2 | 5,458 |
| 3 | 5,631 |
| 4 | 5,342 |
| 5 | 4,921 |
| 6 | 5,418 |
| 7 | 5,765 |
| 8 | 5,351 |
| 9 | 5,449 |
| Total | 55,000 |

The original split manifest remains the authoritative record of actual sample assignments.

### Class Distribution Visualization

![MNIST Class Distribution](../figures/day07_mnist_class_distribution.png)

[Exported Class Distribution](mnist/day07_class_distribution.csv)

---

## Controlled Experimental Subsets

### Day 8 Hyperparameter Tuning Subset

Day 8 uses a balanced training subset to reduce computational requirements during controlled hyperparameter experiments.

| Property | Value |
|---|---|
| Source partition | Historical Day 7 training split |
| Total samples | 10,000 |
| Number of classes | 10 |
| Samples per class | 1,000 |
| Sampling method | Random sampling without replacement within each class |
| Random seed | 42 |
| Hyperparameter configurations | 12 |
| Epochs per configuration | 5 |
| Total tuning epoch records | 60 |

The subset is generated exclusively from the 55,000-image training partition.

The 5,000-image validation partition remains separate.

The official test partition is not used for hyperparameter ranking.

### Tuning Subset Class Distribution

| Digit | Samples |
|---|---:|
| 0 | 1,000 |
| 1 | 1,000 |
| 2 | 1,000 |
| 3 | 1,000 |
| 4 | 1,000 |
| 5 | 1,000 |
| 6 | 1,000 |
| 7 | 1,000 |
| 8 | 1,000 |
| 9 | 1,000 |
| Total | 10,000 |

### Subset Verification

The Day 8 workflow verifies:

- Expected sample count.
- Unique selected training positions.
- Balanced class distribution.
- Valid original MNIST indices.
- Training partition membership.
- Subset manifest availability.

The selected configuration is subsequently trained using the complete historical training partition.

[Day 8 Tuning Subset Manifest](mnist/day08_tuning_subset_manifest.csv)

### Day 9 Framework Comparison Subset

Day 9 recovers the exact Day 8 tuning subset rather than creating a different sample collection.

This allows the NumPy implementation and PyTorch reference implementation to use identical training data.

| Property | NumPy | PyTorch |
|---|---:|---:|
| Training samples | 10,000 | 10,000 |
| Validation samples | 5,000 | 5,000 |
| Official test samples | 10,000 | 10,000 |
| Input features | 784 | 784 |
| Output classes | 10 | 10 |
| Batch size | 128 | 128 |
| Training epochs | 5 | 5 |
| Optimizer updates per epoch | 79 | 79 |
| Total optimizer updates | 395 | 395 |
| Numerical precision | Float64 | Float64 |

The final incomplete batch is retained during training.

The principal comparison uses the same deterministic batch ordering for both implementations.

Dropout is disabled during paired training to avoid differences caused by independent random-number generators.

[Day 9 Comparison Subset Manifest](mnist/day09_comparison_subset_manifest.csv)

### Historical Dataset Size Comparison

| Research Day | Training Samples | Validation Samples | Test Samples |
|---|---:|---:|---:|
| Day 7 | 55,000 | 5,000 | 10,000 |
| Day 8 tuning | 10,000 | 5,000 | Not used for tuning |
| Day 8 final training | 55,000 | 5,000 | 10,000 |
| Day 9 NumPy | 10,000 | 5,000 | 10,000 |
| Day 9 PyTorch | 10,000 | 5,000 | 10,000 |
| Day 10 | No additional training | 5,000 | 10,000 |

Differences in historical model performance should not be attributed exclusively to implementation quality because training dataset sizes and experimental configurations differ.

---

## Dataset Manifest Documentation

### Original MNIST Split Manifest

File:

    mnist/day07_mnist_split_manifest.csv

The split manifest records the relationship between original MNIST samples and experimental partitions.

Principal fields used by the recovery workflow include:

| Field | Description |
|---|---|
| original_partition | Original official MNIST partition |
| original_index | Sample position within the original partition |
| split | Assigned experimental partition |

The original partition and original index together identify a sample.

An index from the official training partition is distinct from the same numerical index in the official test partition.

The manifest contains 70,000 sample records.

### Day 8 Tuning Subset Manifest

File:

    mnist/day08_tuning_subset_manifest.csv

| Field | Description |
|---|---|
| training_position | Position within the recovered training subset |
| original_mnist_index | Original official training image index |
| digit | Associated digit class |

The manifest contains 10,000 selected training records.

### Day 9 Comparison Subset Manifest

File:

    mnist/day09_comparison_subset_manifest.csv

This file preserves the Day 8 tuning subset for the controlled framework comparison.

Its principal fields correspond to those in the original tuning subset manifest.

The comparison workflow verifies that selected indices belong to the historical training partition.

### Day 10 Recovered Split Manifest

File:

    mnist/day10_recovered_mnist_split_manifest.csv

This file preserves the historical partition assignments used for final model restoration and evaluation.

Its SHA-256 fingerprint is compared against the recorded historical split fingerprint.

The final application evaluation therefore uses the same experimental validation and official test partitions.

### Manifest Integrity

The project verifies manifest properties including:

- Expected record counts.
- Unique sample identities.
- Valid original indices.
- Independent training and validation partitions.
- Complete official training partition coverage.
- Preservation of official test indices.
- Historical fingerprint consistency.

---

## Data Leakage Prevention

Data leakage occurs when information unavailable during legitimate training or model selection influences the learning process.

The project uses several controls to reduce this risk.

### Training and Validation Separation

The training and validation partitions use disjoint indices from the original official MNIST training partition.

The verification workflow checks that their intersection is empty.

### Official Test Separation

The official MNIST test partition is not included in the training data.

The test partition is not used directly for:

- Gradient-based parameter updates.
- Early stopping.
- Hyperparameter ranking.
- Final application model selection.

### Controlled Subset Membership

The Day 8 and Day 9 training subsets are selected exclusively from the historical training partition.

Subset indices are checked against the original training indices.

### Exact Image Overlap Investigation

Day 7 investigates exact image overlap between experimental partitions.

This analysis distinguishes between index-level separation and image-content duplication.

Independent sample indices do not necessarily guarantee that image contents are unique.

The measured overlap results are preserved in the corresponding experiment artifact.

[Exact Image Overlap Audit](../experiments/mnist_handwritten_digit_classification/day07_exact_image_overlap_audit.csv)

### Consistent Preprocessing

Pixel normalization uses a fixed transformation based on the known original pixel range.

The transformation does not require estimating normalization parameters from the official test partition.

### Validation-Based Model Selection

Day 8 selects hyperparameters using validation loss.

Day 10 selects the final application checkpoint from the Day 7 and Day 8 candidates using validation cross-entropy.

### Remaining Limitations

The project evaluates the official MNIST test partition across multiple research milestones.

Although the test partition is excluded from training and explicit selection procedures, repeated evaluation can influence broader research decisions.

Consequently, the official test partition should not be described as a completely untouched final benchmark for the entire research programme.

Exact image overlap investigation also does not establish the absence of near-duplicate images or writer-level overlap.

---

## Dataset Integrity Verification

### SHA-256 Fingerprinting

SHA-256 fingerprints are used to establish file identity relative to recorded experimental references.

The principal dataset-related fingerprints include:

- Original MNIST archive fingerprint.
- Original experimental split manifest fingerprint.
- Controlled tuning subset fingerprint.
- Controlled framework comparison subset fingerprint.
- Recovered historical split fingerprint.

### Verification Workflow

    Obtain dataset archive
             |
             v
    Verify archive readability
             |
             v
    Verify required arrays
             |
             v
    Verify dimensions and labels
             |
             v
    Compute SHA-256 fingerprint
             |
             v
    Compare with historical reference
             |
             v
    Restore experimental partitions

### Dataset Fingerprint Verification Example

```python
import hashlib
import json
from pathlib import Path

dataset_path = Path("mnist.npz")

provenance_path = Path(
    "data/mnist/day07_dataset_provenance.json"
)

provenance = json.loads(
    provenance_path.read_text(encoding="utf-8")
)

digest = hashlib.sha256()

with dataset_path.open("rb") as file:
    for block in iter(
        lambda: file.read(1024 * 1024),
        b""
    ):
        digest.update(block)

actual_hash = digest.hexdigest()

expected_hash = provenance["sha256"]

if actual_hash != expected_hash:
    raise ValueError(
        "Dataset fingerprint mismatch."
    )

print("Dataset SHA-256:", actual_hash)
print("Dataset identity: VERIFIED")
```

This example assumes execution from the repository root with the downloaded mnist.npz archive located in that directory.

### Integrity Interpretation

A matching fingerprint establishes that the file contents match the recorded reference.

It does not establish:

- Universal dataset correctness.
- Annotation accuracy for every sample.
- Absence of demographic bias.
- Absence of near-duplicate images.
- Generalization to other datasets.
- Independent authentication of the original data publisher.

---

## Reconstructing the Dataset

The following procedure reconstructs the principal MNIST experimental partitions without retraining the neural network.

### Step 1 — Install Dependencies

Execute the following terminal command:

```bash
python -m pip install numpy pandas
```

### Step 2 — Download the Dataset

Execute the following Python code from the repository root.

```python
import urllib.request
from pathlib import Path

dataset_url = (
    "https://storage.googleapis.com/"
    "tensorflow/tf-keras-datasets/mnist.npz"
)

dataset_path = Path("mnist.npz")

if not dataset_path.is_file():
    urllib.request.urlretrieve(
        dataset_url,
        dataset_path
    )

print("Dataset:", dataset_path)
```

### Step 3 — Verify Dataset Identity

```python
import hashlib
import json

from pathlib import Path

dataset_path = Path("mnist.npz")

provenance = json.loads(
    Path(
        "data/mnist/day07_dataset_provenance.json"
    ).read_text(encoding="utf-8")
)

actual_hash = hashlib.sha256(
    dataset_path.read_bytes()
).hexdigest()

assert actual_hash == provenance["sha256"], (
    "Dataset fingerprint mismatch."
)

print("Dataset identity: VERIFIED")
```

Do not replace the recorded fingerprint merely to bypass a failed verification.

### Step 4 — Load Original MNIST Arrays

```python
import numpy as np

with np.load(
    "mnist.npz",
    allow_pickle=False
) as dataset:

    raw_train_images = dataset["x_train"]
    raw_train_labels = dataset["y_train"]

    raw_test_images = dataset["x_test"]
    raw_test_labels = dataset["y_test"]

assert raw_train_images.shape == (
    60000, 28, 28
)

assert raw_train_labels.shape == (60000,)

assert raw_test_images.shape == (
    10000, 28, 28
)

assert raw_test_labels.shape == (10000,)

assert raw_train_images.dtype == np.uint8
assert raw_test_images.dtype == np.uint8

assert np.isin(
    raw_train_labels,
    np.arange(10)
).all()

assert np.isin(
    raw_test_labels,
    np.arange(10)
).all()

print("Original MNIST arrays: VERIFIED")
```

### Step 5 — Recover the Original Experimental Splits

```python
import pandas as pd
import numpy as np

from pathlib import Path

split_path = Path(
    "data/mnist/day07_mnist_split_manifest.csv"
)

split_manifest = pd.read_csv(split_path)

assert len(split_manifest) == 70000

assert not split_manifest.duplicated(
    ["original_partition", "original_index"]
).any()

train_idx = split_manifest.loc[
    split_manifest["split"].eq("train"),
    "original_index"
].to_numpy(dtype=np.int64)

val_idx = split_manifest.loc[
    split_manifest["split"].eq("validation"),
    "original_index"
].to_numpy(dtype=np.int64)

test_idx = split_manifest.loc[
    split_manifest["split"].eq("test"),
    "original_index"
].to_numpy(dtype=np.int64)

assert len(train_idx) == 55000
assert len(val_idx) == 5000
assert len(test_idx) == 10000

assert len(
    np.intersect1d(train_idx, val_idx)
) == 0

assert np.array_equal(
    np.sort(
        np.concatenate([train_idx, val_idx])
    ),
    np.arange(60000)
)

assert np.array_equal(
    test_idx,
    np.arange(10000)
)

print("Training samples:", len(train_idx))
print("Validation samples:", len(val_idx))
print("Test samples:", len(test_idx))

print("Historical split reconstruction: PASS")
```

For complete historical verification, compare the split manifest SHA-256 fingerprint with the corresponding recorded historical split fingerprint before using the reconstructed partitions.

### Step 6 — Normalize Images

```python
def normalize_images(images):

    return (
        images.reshape(len(images), 784)
        .astype(np.float64)
        / 255.0
    )


X_train = normalize_images(
    raw_train_images[train_idx]
)

X_validation = normalize_images(
    raw_train_images[val_idx]
)

X_test = normalize_images(
    raw_test_images[test_idx]
)

y_train = raw_train_labels[train_idx]

y_validation = raw_train_labels[val_idx]

y_test = raw_test_labels[test_idx]

assert X_train.shape == (55000, 784)

assert X_validation.shape == (5000, 784)

assert X_test.shape == (10000, 784)

assert np.bincount(
    y_validation,
    minlength=10
).tolist() == [500] * 10

print("Preprocessing: PASS")
```

### Step 7 — Encode Labels

```python
Y_train = np.eye(10)[y_train]

Y_validation = np.eye(10)[y_validation]

Y_test = np.eye(10)[y_test]

assert Y_train.shape == (55000, 10)

assert Y_validation.shape == (5000, 10)

assert Y_test.shape == (10000, 10)

assert np.allclose(
    Y_train.sum(axis=1),
    1.0
)

print("One-hot label encoding: PASS")
```

### Step 8 — Restore the Controlled Tuning Subset

```python
subset_manifest = pd.read_csv(
    "data/mnist/day08_tuning_subset_manifest.csv"
)

subset_indices = subset_manifest[
    "original_mnist_index"
].to_numpy(dtype=np.int64)

assert len(subset_indices) == 10000

assert len(
    np.unique(subset_indices)
) == 10000

assert np.isin(
    subset_indices,
    train_idx
).all()

assert len(
    np.intersect1d(
        subset_indices,
        val_idx
    )
) == 0

X_tune = normalize_images(
    raw_train_images[subset_indices]
)

y_tune = raw_train_labels[
    subset_indices
]

Y_tune = np.eye(10)[y_tune]

assert np.array_equal(
    np.bincount(y_tune, minlength=10),
    np.full(10, 1000)
)

print("Tuning samples:", len(X_tune))
print("Balanced tuning subset: VERIFIED")
```

### Step 9 — Verify Day 9 Subset Identity

```python
day8_subset = pd.read_csv(
    "data/mnist/day08_tuning_subset_manifest.csv"
)

day9_subset = pd.read_csv(
    "data/mnist/day09_comparison_subset_manifest.csv"
)

assert day8_subset.equals(day9_subset)

print("Day 8 and Day 9 subset records: IDENTICAL")
```

The original notebook workflow additionally verifies the historical artifact hashes.

### Memory Considerations

The reconstructed Float64 training matrix contains 55,000 samples with 784 features per sample.

Its approximate memory requirement is:

$$
55000 \times 784 \times 8
=
344960000 \text{ bytes}
$$

This corresponds to approximately 329 MiB for the training feature matrix alone.

Additional memory is required for:

- Original image arrays.
- Validation and test matrices.
- One-hot labels.
- Model parameters.
- Intermediate activations.
- Gradients.
- Optimizer state.

CPU-based execution is sufficient, but available memory should be considered when reconstructing all partitions simultaneously.

---

## Application Input Data

The final Day 10 application accepts user-provided handwritten digit images.

Uploaded images differ from the original MNIST arrays and require additional preprocessing.

### Supported Inputs

| Property | Requirement |
|---|---|
| File formats | PNG and JPEG |
| Maximum upload size | 5 MiB |
| Maximum image size | 16 million pixels |
| Expected content | One handwritten digit |
| Digit classes | 0–9 |
| Background | Plain contrasting background recommended |
| Final processed dimensions | 28 × 28 |
| Final representation | Grayscale |

### Application Preprocessing Pipeline

    Uploaded image
           |
           v
    File validation
           |
           v
    Image decoding
           |
           v
    EXIF orientation correction
           |
           v
    Grayscale conversion
           |
           v
    Background polarity estimation
           |
           v
    Foreground digit detection
           |
           v
    Foreground cropping
           |
           v
    Proportional resizing
           |
           v
    Centered 28 × 28 canvas
           |
           v
    Pixel normalization
           |
           v
    Neural network inference

### Background Polarity

MNIST images conventionally contain light digit strokes on dark backgrounds.

User-provided images may instead contain dark digit strokes on light backgrounds.

The application supports:

- Automatic polarity detection.
- Dark digit on light background.
- Light digit on dark background.

### Foreground Processing

The preprocessing implementation estimates the image background and identifies foreground content.

The digit is cropped and proportionally resized to fit within a 20 × 20 region.

It is then centered within a 28 × 28 grayscale canvas.

This procedure approximates the expected MNIST input representation.

It does not guarantee exact equivalence to the original MNIST image preparation process.

### Preprocessing Visualization

![Application Preprocessing Pipeline](../figures/day10_application_preprocessing_pipeline.png)

### Input Validation

The application investigates rejection of invalid inputs including:

- Empty uploads.
- Invalid image bytes.
- Oversized uploads.
- Blank white images.
- Blank black images.
- Unsupported input object types.
- Incorrect MNIST image dimensions.
- Invalid pixel ranges.
- Nonfinite pixel values.
- Invalid polarity settings.

### Application Verification

| Experiment | Scope |
|---|---:|
| Image preprocessing checks | 5 |
| Invalid input checks | 10 |
| Individual inference consistency | 100 samples |
| Transformed-image inference | 10 samples |
| Inference timing trials | 30 |

Individual inference consistency compares application predictions with previously evaluated model predictions.

It does not establish that all tested predictions are correct.

The transformed-image experiment investigates application functionality using altered MNIST samples.

It does not constitute an independent external handwriting benchmark.

### Relevant Source Modules

- [image_preprocessing.py](../src/image_preprocessing.py)
- [application_inference.py](../src/application_inference.py)
- [mnist_inference.py](../src/mnist_inference.py)

### Application Documentation

[Handwritten Digit Recognition Application](../application/README.md)

---

## Research Visualizations

Dataset-related visualizations support interpretation of experimental inputs, class distributions and classification behaviour.

### MNIST Sample Images

![MNIST Sample Images](../figures/day07_mnist_sample_images.png)

### Class Distribution

![Class Distribution](../figures/day07_mnist_class_distribution.png)

### Per-Class Classification Performance

![Per-Class Performance](../figures/day07_per_class_performance.png)

### Classification Errors

![Misclassified Digits](../figures/day07_misclassified_digit_examples.png)

### Final Application Predictions

![Final Application Predictions](../figures/day10_application_digit_predictions.png)

### Application Image Preprocessing

![Application Image Preprocessing](../figures/day10_application_preprocessing_pipeline.png)

### Final Classification Confusion Matrix

![Final Confusion Matrix](../figures/day10_final_confusion_matrix.png)

The figures are generated from the corresponding experimental data and model outputs.

[Complete Research Figure Collection](../figures/)

---

## Dataset-Related Research Evidence

### Day 7

| Artifact | Purpose |
|---|---|
| [Dataset Inventory](mnist/day07_dataset_inventory.csv) | Official MNIST structure |
| [Dataset Provenance](mnist/day07_dataset_provenance.json) | Original dataset identity |
| [Split Manifest](mnist/day07_mnist_split_manifest.csv) | Experimental partition assignments |
| [Class Distribution](mnist/day07_class_distribution.csv) | Class distribution records |
| [Preprocessing Verification](../experiments/mnist_handwritten_digit_classification/day07_preprocessing_verification.csv) | Preprocessing checks |
| [Exact Image Overlap Audit](../experiments/mnist_handwritten_digit_classification/day07_exact_image_overlap_audit.csv) | Image-content overlap investigation |

### Day 8

| Artifact | Purpose |
|---|---|
| [Dataset Provenance](mnist/day08_dataset_provenance.json) | Historical dataset recovery |
| [Tuning Subset](mnist/day08_tuning_subset_manifest.csv) | Balanced training subset |
| [Recovered Split Manifest](../experiments/hyperparameter_tuning_and_regularization/day08_recovered_mnist_split_manifest.csv) | Original split preservation |
| [Hyperparameter Configurations](../experiments/hyperparameter_tuning_and_regularization/day08_hyperparameter_configurations.csv) | Controlled experimental settings |

### Day 9

| Artifact | Purpose |
|---|---|
| [Dataset Provenance](mnist/day09_dataset_provenance.json) | Dataset and subset fingerprints |
| [Comparison Subset](mnist/day09_comparison_subset_manifest.csv) | Identical framework training data |
| [Dataset Verification](../experiments/pytorch_comparison_and_error_analysis/day09_dataset_verification.csv) | Experimental sample verification |
| [Test Predictions](../experiments/pytorch_comparison_and_error_analysis/day09_test_predictions.csv) | Individual framework predictions |

### Day 10

| Artifact | Purpose |
|---|---|
| [Final Dataset Provenance](mnist/day10_dataset_provenance.json) | Historical dataset continuity |
| [Recovered Split Manifest](mnist/day10_recovered_mnist_split_manifest.csv) | Final partition recovery |
| [Dataset Verification](../experiments/final_reproducibility_audit_and_application/day10_dataset_verification.csv) | Final partition verification |
| [Historical Metric Reproduction](../experiments/final_reproducibility_audit_and_application/day10_historical_metric_reproduction.csv) | Restored benchmark evaluation |
| [Image Preprocessing Tests](../experiments/final_reproducibility_audit_and_application/day10_image_preprocessing_tests.csv) | Application preprocessing verification |
| [Invalid Input Tests](../experiments/final_reproducibility_audit_and_application/day10_invalid_application_input_tests.csv) | Application input rejection |
| [Uploaded Image Tests](../experiments/final_reproducibility_audit_and_application/day10_uploaded_image_inference_tests.csv) | Transformed-image inference |
| [Final Test Predictions](../experiments/final_reproducibility_audit_and_application/day10_final_test_predictions.csv) | Final individual benchmark predictions |

---

## Dataset Limitations

### Controlled Benchmark

MNIST represents a relatively controlled handwritten digit recognition problem.

It does not capture the full complexity of real-world document recognition.

### Image Resolution

The original images contain only 28 × 28 pixels.

Fine-grained visual information may be lost at this resolution.

### Class Coverage

The dataset contains only ten digit classes.

It does not contain a dedicated class for:

- Letters.
- Symbols.
- Multiple handwritten digits.
- Blank documents.
- Arbitrary photographs.
- Non-digit objects.

### Class Imbalance

The original MNIST training and test partitions are not perfectly balanced.

Balanced validation and tuning subsets are used for specific research purposes.

### Synthetic Dataset Limitations

Synthetic nonlinear classification data provides a controlled experimental environment.

It does not establish equivalent performance on naturally occurring data distributions.

### Reduced Tuning Subset

The Day 8 tuning experiments use 10,000 training samples rather than the complete 55,000-image training partition.

Hyperparameter rankings obtained from the smaller subset may differ from rankings obtained using the full dataset.

### Single Principal Random Seed

The principal dataset subset selection and training experiments use a fixed random seed.

The research does not establish statistical robustness across a comprehensive range of random seeds and alternative partitions.

### Benchmark Reuse

The official MNIST test partition is evaluated across multiple research milestones.

Repeated benchmark use limits its independence as a final unseen evaluation dataset.

### Writer-Level Independence

The project does not independently reconstruct writer identities or establish writer-level separation beyond the supplied dataset partitions.

### Near-Duplicate Images

Exact image overlap investigation does not establish the absence of visually similar or near-duplicate samples.

### Uploaded Image Distribution

User-provided handwriting may differ substantially from MNIST in:

- Stroke thickness.
- Writing style.
- Image orientation.
- Background complexity.
- Lighting.
- Contrast.
- Camera quality.
- Digit position.

### Application Preprocessing

Automatic polarity estimation and foreground detection may fail on complex or poorly contrasted images.

The preprocessing workflow is not a complete document image analysis system.

### External Evaluation

The final application is not evaluated against a large independent collection of newly captured handwriting.

Its MNIST benchmark accuracy should not be interpreted as guaranteed real-world accuracy.

---

## Ethical Considerations

The project uses publicly available benchmark data and artificially generated numerical examples for educational and research purposes.

The research does not attempt to identify individuals from handwriting.

### Responsible Dataset Usage

The project emphasizes:

- Transparent dataset provenance.
- Reproducible experimental partitions.
- Accurate reporting of measured results.
- Explicit disclosure of limitations.
- Avoidance of unsupported performance claims.
- Respect for applicable dataset usage conditions.

### User-Provided Images

The final application processes uploaded images for digit classification.

Users should avoid uploading images containing unnecessary personal or confidential information.

The application is not intended for:

- Identity verification.
- Financial document processing.
- Medical decision-making.
- High-stakes automated decisions.

### Dataset Redistribution

The original MNIST archive is not redistributed within this repository.

Users should obtain the dataset from the documented source and review the applicable dataset usage and licensing conditions.

### Research Transparency

AI-assisted development and debugging were used during the research workflow.

The project preserves experimental execution records, verification artifacts and dataset fingerprints as evidence supporting its reported findings.

---

## Future Dataset Research

Potential dataset-related research extensions include:

- Independent external handwriting evaluation.
- Multi-seed dataset partition experiments.
- Stratified cross-validation.
- Near-duplicate image detection.
- Writer-level analysis where metadata is available.
- Image rotation experiments.
- Translation and scaling augmentation.
- Stroke thickness augmentation.
- Noise robustness experiments.
- Contrast variation experiments.
- Improved foreground segmentation.
- Center-of-mass digit alignment.
- Multi-digit image datasets.
- Out-of-distribution input evaluation.
- Fashion-MNIST classification.
- Extended handwritten character recognition.
- Dataset shift investigation.
- Independent final holdout evaluation.

These are proposed future investigations rather than completed research milestones.

---

## References

### MNIST

LeCun, Y., Bottou, L., Bengio, Y., and Haffner, P. (1998).

Gradient-Based Learning Applied to Document Recognition.

Proceedings of the IEEE, 86(11), 2278–2324.

https://doi.org/10.1109/5.726791

### MNIST Dataset Documentation

https://yann.lecun.com/exdb/mnist/

### Experimental Dataset Download

https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz

### Keras MNIST Dataset Documentation

https://keras.io/api/datasets/mnist/

### NumPy Documentation

https://numpy.org/doc/

### Pandas Documentation

https://pandas.pydata.org/docs/

### Pillow Documentation

https://pillow.readthedocs.io/

### Python Hashlib Documentation

https://docs.python.org/3/library/hashlib.html

---

## Related Project Documentation

- [Main Project README](../README.md)
- [Research Notebooks](../notebooks/)
- [Experimental Results](../experiments/)
- [Research Figures](../figures/)
- [Model Checkpoints](../models/)
- [Reusable Source Modules](../src/)
- [Final Application](../application/)

---

## Author

**Darma**

Independent AI learner and aspiring artificial intelligence researcher.

NeuralNetwork-FromScratch forms part of an independent artificial intelligence learning and research portfolio investigating neural network mathematics, scientific computing, machine learning implementation and reproducible experimental methodology.

---

## License

See the repository's [LICENSE](../LICENSE) file for the applicable project licensing terms.

Third-party datasets and software remain subject to their respective licenses and usage conditions.

The project license does not automatically replace the licensing conditions of external datasets.

---

## Dataset Documentation Status

**Completed — Days 1–10**

This directory documents:

- Mathematical and synthetic research inputs.
- Synthetic nonlinear classification data.
- MNIST dataset acquisition.
- Dataset provenance.
- Image preprocessing.
- Experimental partition assignments.
- Class distribution.
- Balanced tuning subsets.
- Controlled framework comparison subsets.
- Historical dataset recovery.
- Dataset fingerprint verification.
- Data leakage prevention.
- Application input requirements.
- Dataset limitations.
- Reproducibility procedures.

The exported manifests and provenance records provide the principal evidence supporting consistent dataset usage throughout the research programme.

---

**NeuralNetwork-FromScratch**

*Reproducible data, transparent methodology and evidence-based artificial intelligence research.*

**Researcher: Darma**
