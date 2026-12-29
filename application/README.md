

# Handwritten Digit Recognition Application

## NeuralNetwork-FromScratch — From Mathematical Foundations to Practical AI

![Python](https://img.shields.io/badge/Python-3.x-blue)
![NumPy](https://img.shields.io/badge/Inference-NumPy-013243)
![Streamlit](https://img.shields.io/badge/Interface-Streamlit-FF4B4B)
![Dataset](https://img.shields.io/badge/Dataset-MNIST-orange)
![Classes](https://img.shields.io/badge/Digit%20Classes-10-blue)
![Model](https://img.shields.io/badge/Model-From%20Scratch-success)
![Integrity](https://img.shields.io/badge/Integrity-SHA256-blue)
![Research](https://img.shields.io/badge/Research-Days%201--10-success)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

## Overview

The Handwritten Digit Recognition Application is the final practical deliverable of the NeuralNetwork-FromScratch research programme.

The application demonstrates how an artificial neural network implemented directly using Python and NumPy can be transformed into an interactive artificial intelligence system.

The underlying neural network was developed progressively across ten research milestones covering mathematical foundations, activation functions, forward propagation, loss functions, numerical gradient checking, manual backpropagation, optimization, MNIST classification, regularization and independent PyTorch verification.

The final application uses a previously trained neural network selected according to validation performance.

Streamlit provides the interactive user interface.

Users can upload an image containing a handwritten digit, inspect its preprocessed representation and obtain a predicted digit together with the model's confidence and class probability distribution.

The application performs inference using NumPy.

PyTorch is not required for application inference, and no neural network retraining is performed during normal application execution.

---

## Table of Contents

- [Application Objectives](#application-objectives)
- [Application Features](#application-features)
- [Research Development Roadmap](#research-development-roadmap)
- [Application Architecture](#application-architecture)
- [Directory Structure](#directory-structure)
- [System Requirements](#system-requirements)
- [Installation](#installation)
- [Launching the Application](#launching-the-application)
- [Using the Application](#using-the-application)
- [Input Requirements](#input-requirements)
- [Image Preprocessing](#image-preprocessing)
- [Neural Network Architecture](#neural-network-architecture)
- [Application Model Selection](#application-model-selection)
- [Model Restoration](#model-restoration)
- [Application Configuration](#application-configuration)
- [Programmatic Inference](#programmatic-inference)
- [Application Verification](#application-verification)
- [Computational Performance](#computational-performance)
- [Research Visualizations](#research-visualizations)
- [Application Integrity Verification](#application-integrity-verification)
- [Troubleshooting](#troubleshooting)
- [Security and Privacy Considerations](#security-and-privacy-considerations)
- [Application Limitations](#application-limitations)
- [Future Development](#future-development)
- [References](#references)
- [Author](#author)

---

## Application Objectives

The principal application objectives are to:

1. Demonstrate practical inference using a neural network implemented from first principles.
2. Restore a previously trained NumPy neural network.
3. Preserve the identity of the selected historical model.
4. Verify model checkpoint integrity using SHA-256.
5. Accept user-provided handwritten digit images.
6. Validate uploaded image files.
7. Convert uploaded images into MNIST-compatible representations.
8. Support automatic and manual background polarity selection.
9. Perform single-digit classification.
10. Present the predicted digit and model confidence.
11. Visualize the complete ten-class probability distribution.
12. Verify inference consistency against historical model predictions.
13. Investigate application computational performance.
14. Provide a reusable standalone application.
15. Document application limitations and reproducibility procedures.

---

## Application Features

| Feature | Description |
|---|---|
| Interactive interface | Streamlit-based application |
| Image uploads | PNG and JPEG |
| Digit recognition | Classification of digits from 0 to 9 |
| Automatic polarity | Automatic background polarity estimation |
| Manual polarity | User-selectable background orientation |
| Image preprocessing | Grayscale conversion, cropping, resizing and centering |
| Processed image preview | Inspection of the prepared digit |
| Model inference | Custom NumPy neural network |
| Prediction confidence | Maximum predicted class probability |
| Probability visualization | Distribution across all ten digit classes |
| Model restoration | Previously trained JSON checkpoint |
| Integrity verification | SHA-256 checkpoint fingerprint |
| Invalid input handling | Rejection of selected unsupported or invalid inputs |
| CPU execution | No GPU required |
| Standalone operation | Independent of the original notebook state |
| Training requirement | No retraining during inference |
| PyTorch requirement | Not required for final application inference |

---

## Research Development Roadmap

The final application is the result of ten progressive research milestones.

| Day | Research Milestone | Contribution to the Application |
|---|---|---|
| 1 | Mathematical Foundations and Artificial Neurons | Fundamental neuron computations |
| 2 | Activation Functions and Forward Propagation | Reusable neural network forward computations |
| 3 | Loss Functions and Numerical Gradient Checking | Training objectives and derivative verification |
| 4 | Backpropagation from First Principles | Manual parameter-gradient computation |
| 5 | Gradient Descent and Optimization | Trainable parameter updates |
| 6 | Complete Trainable Neural Network | Training infrastructure and checkpoint restoration |
| 7 | MNIST Handwritten Digit Classification | Full-dataset trained digit recognition model |
| 8 | Hyperparameter Tuning and Regularization | Alternative validation-selected model |
| 9 | PyTorch Comparison and Error Analysis | Independent numerical verification |
| 10 | Final Reproducibility Audit and Application | Model selection, preprocessing and standalone inference |

### Day 1 — Mathematical Foundations

Established the elementary mathematical operations underlying artificial neurons.

The final application depends on these operations whenever the trained network calculates weighted inputs and biases.

### Day 2 — Forward Propagation

Introduced activation functions, parameter initialization, dense layers and multilayer forward propagation.

These components form the principal computational mechanism used during application inference.

### Day 3 — Loss Functions and Gradient Verification

Established objective functions and numerical gradient verification procedures.

These experiments supported investigation of the mathematical correctness of the training implementation.

### Day 4 — Manual Backpropagation

Implemented analytical gradient propagation through multiple neural network layers.

Although the final application does not perform backpropagation during inference, the selected model parameters were obtained through the manually implemented learning process.

### Day 5 — Optimization

Introduced gradient-based optimization algorithms and gradient clipping.

These components enabled the neural network to update its trainable parameters during historical training.

### Day 6 — Complete Training Infrastructure

Integrated the mathematical and optimization components into a complete training system.

Persistent checkpointing and model restoration established the foundation for recovering trained models without repeating training.

### Day 7 — MNIST Classification

Trained and evaluated the principal NumPy handwritten digit classification model.

The selected Day 7 checkpoint became one of the two candidates for the final application.

### Day 8 — Hyperparameter Tuning and Regularization

Investigated twelve hyperparameter configurations, including alternative architectures, learning rates, batch sizes, L2 regularization and dropout.

The validation-selected configuration was trained using the full historical training partition.

Its checkpoint became the second candidate for the final application.

### Day 9 — Independent PyTorch Verification

Compared the NumPy implementation against equivalent PyTorch computations.

The research investigated forward propagation, gradients, optimizer updates, training trajectories and classification behaviour.

These experiments provide independent numerical evidence supporting the tested NumPy implementation.

### Day 10 — Final Application

Recovered historical source modules and trained checkpoints.

Selected the final application model using validation cross-entropy.

Implemented uploaded-image preprocessing, verified model restoration, standalone inference and the Streamlit interface.

The final milestone also investigated invalid input handling, inference consistency, computational performance and historical artifact integrity.

[Complete Research Documentation](../experiments/README.md)

---

## Application Architecture

### High-Level Architecture

    User
      |
      v
    Streamlit interface
      |
      v
    Uploaded PNG or JPEG image
      |
      v
    Image validation
      |
      v
    Image preprocessing
      |
      v
    Prepared 28 × 28 grayscale image
      |
      v
    Flattening and normalization
      |
      v
    Verified NumPy neural network
      |
      v
    Forward propagation
      |
      v
    Softmax probabilities
      |
      v
    Predicted digit and confidence
      |
      v
    Probability visualization

### Application Components

| Component | Responsibility |
|---|---|
| app.py | Streamlit interface and user interaction |
| application_config.json | Model and application configuration |
| image_preprocessing.py | Uploaded-image validation and preprocessing |
| application_inference.py | Model restoration and digit classification |
| network.py | Principal NumPy neural network |
| regularized_network.py | Regularization-capable neural network |
| day10_application_model.json | Selected trained model checkpoint |
| requirements.txt | Application dependencies |
| config.toml | Streamlit runtime configuration |

### Separation of Responsibilities

The application separates the user interface from the mathematical inference implementation.

This allows the trained model to be used:

- Through the Streamlit interface.
- Through ordinary Python scripts.
- Through notebook-based inference experiments.
- Through future alternative interfaces.

The neural network inference engine does not depend on Streamlit for its mathematical computations.

---

## Directory Structure

The application uses the following repository structure.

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
    |-- models/
    |   `-- day10_application_model.json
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
    |   `-- application_inference.py
    |
    |-- figures/
    |
    |-- experiments/
    |
    |-- notebooks/
    |
    |-- requirements.txt
    |-- LICENSE
    `-- README.md

### Essential Application Files

| File | Purpose |
|---|---|
| [app.py](app.py) | Application entry point |
| [application_config.json](application_config.json) | Application model configuration |
| [Application Model](../models/day10_application_model.json) | Trained neural network checkpoint |
| [Image Preprocessing](../src/image_preprocessing.py) | Image preparation |
| [Application Inference](../src/application_inference.py) | Verified model restoration and prediction |
| [requirements.txt](../requirements.txt) | Dependency installation |
| [Streamlit Configuration](../.streamlit/config.toml) | Application runtime settings |

The complete source directory should be retained when distributing the application.

---

## System Requirements

### Hardware Requirements

| Component | Requirement |
|---|---|
| Processor | Standard CPU |
| GPU | Not required |
| Memory | Sufficient memory for Python, dependencies and model restoration |
| Storage | Sufficient space for the repository and Python environment |
| Display | Web browser capable of displaying Streamlit applications |

A conventional laptop is sufficient for the intended educational inference workload.

### Software Requirements

- Python compatible with the pinned application dependencies.
- pip.
- A modern web browser.
- Git, if cloning the repository.
- Internet access for initial dependency installation.

### Supported Operating Systems

The application uses cross-platform Python libraries and is intended to run on:

- Windows.
- Linux.
- macOS.

The original research workflow was executed using Google Colab.

Compatibility across every operating system and Python version has not been independently established.

### Principal Dependencies

| Dependency | Purpose |
|---|---|
| NumPy | Neural network computations |
| Pandas | Structured application results |
| Pillow | Image decoding and preprocessing |
| Streamlit | Interactive application interface |

The exact dependency versions are recorded in:

[requirements.txt](../requirements.txt)

PyTorch is only required for reproducing the independent Day 9 reference experiments.

---

## Installation

### Method 1 — Download the GitHub Repository

1. Open the NeuralNetwork-FromScratch GitHub repository.
2. Select the Code button.
3. Select Download ZIP.
4. Extract the downloaded archive.
5. Open the extracted repository folder.
6. Open a terminal inside the repository root.

The repository root is the directory containing:

    requirements.txt
    application/
    models/
    src/

Do not open the terminal exclusively inside the application directory when following the root-based commands below.

### Method 2 — Clone the Repository

Copy the repository's HTTPS URL from GitHub.

Replace REPOSITORY_URL in the following command with the actual URL.

```bash
git clone REPOSITORY_URL
```

Enter the repository directory:

```bash
cd NeuralNetwork-FromScratch
```

### Method 3 — Use the Standalone Application Archive

The Day 10 research notebook generates a standalone application archive.

    neural_network_digit_recognizer.zip

If this archive is available:

1. Download the archive.
2. Extract its contents.
3. Locate the directory containing requirements.txt.
4. Open a terminal in that directory.
5. Follow the installation instructions below.

The standalone application does not require the complete historical research archives.

---

### Windows Installation

Open PowerShell or the Visual Studio Code terminal inside the repository root.

#### Step 1 — Verify Python

```powershell
python --version
```

If the python command is unavailable, try:

```powershell
py --version
```

#### Step 2 — Create a Virtual Environment

```powershell
python -m venv .venv
```

Alternatively, when using the Windows Python launcher:

```powershell
py -m venv .venv
```

#### Step 3 — Upgrade pip

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

#### Step 4 — Install Application Dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Using the virtual environment's Python executable directly avoids requiring PowerShell activation-script permissions.

#### Step 5 — Verify Dependencies

```powershell
.\.venv\Scripts\python.exe -m pip check
```

---

### Linux and macOS Installation

Open a terminal inside the repository root.

#### Step 1 — Verify Python

```bash
python3 --version
```

#### Step 2 — Create a Virtual Environment

```bash
python3 -m venv .venv
```

#### Step 3 — Upgrade pip

```bash
.venv/bin/python -m pip install --upgrade pip
```

#### Step 4 — Install Dependencies

```bash
.venv/bin/python -m pip install -r requirements.txt
```

#### Step 5 — Verify Dependencies

```bash
.venv/bin/python -m pip check
```

---

### Verify Application File Availability

Before launching the application, verify that the essential files exist.

The following Python example assumes execution from the repository root.

```python
from pathlib import Path

ROOT = Path.cwd()

required_files = [
    "requirements.txt",
    "application/app.py",
    "application/application_config.json",
    "models/day10_application_model.json",
    "src/network.py",
    "src/regularized_network.py",
    "src/image_preprocessing.py",
    "src/application_inference.py"
]

missing_files = []

for filename in required_files:

    path = ROOT / filename

    if path.is_file():

        print("Available:", filename)

    else:

        missing_files.append(filename)

if missing_files:

    raise FileNotFoundError(
        "Missing application files:\n"
        + "\n".join(missing_files)
    )

print("Essential application files: VERIFIED")
```

This checks essential file availability.

It does not replace complete dependency or artifact integrity verification.

---

## Launching the Application

### Windows

Run the following command from the repository root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run application/app.py
```

### Linux and macOS

```bash
.venv/bin/python -m streamlit run application/app.py
```

### Using an Existing Python Environment

If the dependencies are already installed in the active environment:

```bash
python -m streamlit run application/app.py
```

### Open the Application

Streamlit normally starts the local application at:

http://localhost:8501

Open the local URL displayed in the terminal if a different port is assigned.

### Stop the Application

Return to the terminal and press:

    Ctrl + C

### Important Execution Note

The Streamlit launch commands are terminal commands.

They are not ordinary Python statements.

Do not paste them directly into a standard Python code cell without appropriate shell execution syntax.

---

## Running in Google Colab

The original Day 10 research notebook contains automated standalone inference and Streamlit startup verification.

For research reproduction, use the original notebook workflow.

### Install Dependencies from a Notebook

If the Day 10 export directory is already available:

```python
import subprocess
import sys
from pathlib import Path

requirements_path = (
    Path(EXPORT_DIR)
    / "requirements.txt"
)

assert requirements_path.is_file(), (
    "Generate the requirements file first."
)

subprocess.check_call([
    sys.executable,
    "-m",
    "pip",
    "install",
    "-r",
    str(requirements_path)
])

print("Application dependencies: READY")
```

This example assumes EXPORT_DIR has already been initialized by the Day 10 notebook.

### Notebook Verification

The Day 10 workflow includes:

- Standalone inference testing.
- Application import verification.
- Streamlit startup testing.
- Model fingerprint rejection testing.
- Image preprocessing verification.

These checks do not require exposing a publicly accessible application URL.

Google Colab's localhost is not the same as the local browser's localhost.

For interactive use, running the extracted application on a local computer is recommended.

[Day 10 Research Notebook](../notebooks/10_final_reproducibility_audit_and_application.ipynb)

---

## Using the Application

### Step 1 — Prepare a Handwritten Digit

Write a single digit from zero to nine on a plain background.

A dark pen on white paper is recommended.

Use clear, sufficiently thick strokes.

### Step 2 — Capture the Image

Take a photograph or scan the handwritten digit.

Crop the image so that it contains one clearly visible digit.

Avoid unnecessary surrounding text or objects.

### Step 3 — Save the Image

Save the image as:

- PNG.
- JPEG.

### Step 4 — Upload the Image

Open the running Streamlit application.

Use the image upload control to select the prepared image.

### Step 5 — Select Background Polarity

Choose the appropriate background polarity.

| Mode | Description |
|---|---|
| Automatic | Application estimates background polarity |
| Dark on light | Dark handwritten digit on a light background |
| Light on dark | Light handwritten digit on a dark background |

Automatic mode is recommended for an initial attempt.

Manual selection may improve preprocessing when automatic estimation is incorrect.

### Step 6 — Inspect the Processed Image

Review the prepared 28 × 28 grayscale image.

The digit should appear clearly against a dark background.

Check that:

- The complete digit remains visible.
- Important strokes have not been removed.
- The digit is reasonably centered.
- The foreground is distinguishable from the background.

### Step 7 — Recognize the Digit

Select the recognition control in the application.

The restored NumPy neural network processes the prepared image.

### Step 8 — Review the Prediction

The application presents:

- Predicted digit.
- Model confidence.
- Class probabilities.

The predicted digit corresponds to the class with the largest output probability.

### Step 9 — Investigate Incorrect Predictions

If the predicted digit is incorrect:

- Improve image contrast.
- Crop the image more closely.
- Remove unnecessary background content.
- Select the background polarity manually.
- Rewrite the digit more clearly.
- Upload another image.

The model may still produce incorrect predictions even when preprocessing appears satisfactory.

---

## Input Requirements

### Supported File Formats

| Format | Supported |
|---|---|
| PNG | Yes |
| JPEG | Yes |
| JPG | Yes, when encoded as JPEG |
| PDF | No |
| GIF | No |
| SVG | No |
| Video | No |

### Input Configuration

| Property | Requirement |
|---|---|
| Maximum upload size | 5 MiB |
| Maximum upload bytes | 5,242,880 |
| Maximum image pixel count | 16,000,000 |
| Expected content | One handwritten digit |
| Supported digit classes | 0–9 |
| Final image width | 28 pixels |
| Final image height | 28 pixels |
| Final image channels | 1 |
| Final image data type | uint8 |
| Final image pixel range | 0–255 |
| Normalized model input range | 0–1 |
| Flattened model input | 784 features |

### Recommended Input Characteristics

- One clearly visible handwritten digit.
- Plain background.
- Strong foreground contrast.
- Minimal shadows.
- Minimal image noise.
- No overlapping objects.
- No additional handwritten characters.
- Complete digit strokes.
- Reasonably upright orientation.

### Unsupported Recognition Tasks

The application does not perform:

- Multi-digit number recognition.
- Handwritten word recognition.
- Handwritten sentence recognition.
- General optical character recognition.
- Document layout analysis.
- Reliable arbitrary object detection.
- Handwriting-based identity verification.

---

## Image Preprocessing

The final application converts user-provided images into a representation compatible with the trained MNIST neural network.

### Preprocessing Module

[image_preprocessing.py](../src/image_preprocessing.py)

### Complete Preprocessing Pipeline

    Uploaded image bytes
             |
             v
    Validate input type
             |
             v
    Validate file size
             |
             v
    Decode image
             |
             v
    Verify supported image format
             |
             v
    Verify image pixel count
             |
             v
    Correct EXIF orientation
             |
             v
    Handle image transparency
             |
             v
    Convert to grayscale
             |
             v
    Estimate background polarity
             |
             v
    Correct foreground polarity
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
    Center on 28 × 28 canvas
             |
             v
    Return prepared image

### Stage 1 — Input Validation

The preprocessing module checks the uploaded input type and file size.

Empty or unsupported inputs are rejected.

### Stage 2 — Image Decoding

Pillow is used to decode the uploaded image.

The supported encoded image formats are PNG and JPEG.

### Stage 3 — Orientation Correction

EXIF orientation information is applied where available.

This helps preserve the intended orientation of photographs captured using compatible devices.

It does not automatically recognize or correct every rotated handwritten digit.

### Stage 4 — Transparency Handling

Images containing transparency are composited onto a suitable background before grayscale conversion.

### Stage 5 — Grayscale Conversion

The uploaded image is converted into a single-channel grayscale representation.

Color information is not required by the trained MNIST classifier.

### Stage 6 — Background Polarity Estimation

MNIST conventionally represents light digit strokes on dark backgrounds.

User-provided images may instead contain dark strokes on light backgrounds.

The application supports automatic polarity estimation and manual polarity selection.

The automatic mode uses image-border intensity information to estimate the background.

### Stage 7 — Foreground Detection

The preprocessing implementation identifies pixels associated with the visible digit.

Images with insufficient foreground contrast may be rejected.

Foreground detection is based on image intensity rather than a separately trained segmentation model.

### Stage 8 — Foreground Cropping

The detected foreground region is cropped to reduce unnecessary surrounding background.

### Stage 9 — Proportional Resizing

The cropped digit is proportionally resized to fit within a 20 × 20 region.

Preserving the aspect ratio reduces unnecessary geometric distortion.

### Stage 10 — Digit Centering

The resized digit is centered within a 28 × 28 grayscale canvas.

The result approximates the input representation expected by the trained MNIST model.

### Preprocessing Visualization

![Application Preprocessing Pipeline](../figures/day10_application_preprocessing_pipeline.png)

### Final Prepared Image

| Property | Value |
|---|---|
| Shape | (28, 28) |
| Data type | uint8 |
| Pixel range | 0–255 |
| Background | Dark |
| Foreground | Light digit strokes |

### Normalization for Neural Network Inference

Before inference, the prepared image is flattened into a vector containing 784 features.

The pixel values are converted to Float64 and normalized using:

$$
x_{\text{normalized}}=\frac{x}{255}
$$

The resulting feature matrix has shape:

    (1, 784)

### Preprocessing Limitations

The preprocessing pipeline approximates the expected MNIST input representation.

It does not guarantee equivalent image preparation for every uploaded photograph.

Complex backgrounds, unusual lighting, rotated digits and weak foreground contrast may reduce recognition performance.

---

## Neural Network Architecture

### Principal Historical Architecture

The principal Day 7 and Day 9 MNIST architecture is:

    784 → 128 → 64 → 10

### Architecture Diagram

    Input Layer
    784 normalized features
              |
              v
    Hidden Layer 1
    128 neurons
    ReLU activation
              |
              v
    Hidden Layer 2
    64 neurons
    ReLU activation
              |
              v
    Output Layer
    10 neurons
              |
              v
    Softmax probabilities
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

### Alternative Historical Architectures

Day 8 investigates alternative network widths and depths.

| Architecture | Trainable Parameters |
|---|---:|
| 784–128–64–10 | 109,386 |
| 784–64–32–10 | 52,650 |
| 784–128–10 | 101,770 |

The final application architecture depends on the selected historical checkpoint.

The application should not automatically be assumed to use the principal Day 7 architecture.

The exact selected architecture is recorded in:

[application_config.json](application_config.json)

### Forward Propagation

For each dense layer:

$$
Z=XW+b
$$

The hidden activation is:

$$
A=f(Z)
$$

### ReLU Activation

$$
f(z)=\max(0,z)
$$

### Softmax Output

The output logits are transformed into a probability distribution.

$$
p_i=
\frac{e^{z_i}}
{\sum_{j=1}^{10}e^{z_j}}
$$

A numerically stable implementation subtracts the maximum logit before exponentiation.

### Predicted Digit

$$
\hat{y}=\arg\max_k p_k
$$

### Prediction Confidence

$$
C=\max_k p_k
$$

Confidence represents the largest model-generated class probability.

It is not a guarantee of prediction correctness.

### Inference Behaviour

The application:

- Restores trained parameters.
- Performs forward propagation.
- Produces class probabilities.
- Selects the most probable digit.

The application does not:

- Calculate training gradients.
- Perform optimizer updates.
- Retrain the neural network.
- Apply stochastic dropout during inference.

[Complete Model Documentation](../models/README.md)

---

## Application Model Selection

### Historical Model Candidates

The final application model is selected from two previously trained candidates.

| Candidate | Origin | Training Samples |
|---|---|---:|
| Original MNIST neural network | Day 7 | 55,000 |
| Selected regularization-capable neural network | Day 8 | 55,000 |

### Candidate Checkpoints

- [Day 7 Model](../models/day07_mnist_best_checkpoint.json)
- [Day 8 Model](../models/day08_selected_model_checkpoint.json)

### Dataset Configuration

| Partition | Samples |
|---|---:|
| Historical training | 55,000 |
| Historical validation | 5,000 |
| Official MNIST test | 10,000 |

### Selection Criterion

The final model is selected using validation cross-entropy.

$$
M^*=
\arg\min_{M\in\{M_7,M_8\}}
L_{\text{validation}}(M)
$$

The official test accuracy is not used directly to rank the two candidates.

### Selection Procedure

    Restore Day 7 candidate
              |
              v
    Evaluate validation partition
              |
              |
    Restore Day 8 candidate
              |
              v
    Evaluate validation partition
              |
              v
    Compare validation cross-entropy
              |
              v
    Select final checkpoint
              |
              v
    Reproduce historical test metrics
              |
              v
    Preserve application model
              |
              v
    Verify checkpoint fingerprint

### Model Selection Visualization

![Application Model Selection](../figures/day10_model_selection_comparison.png)

### Final Application Checkpoint

[day10_application_model.json](../models/day10_application_model.json)

The selected model retains its historically trained parameter values.

No additional full MNIST training run is performed during Day 10.

### Authoritative Selection Records

- [Candidate Validation Comparison](../experiments/final_reproducibility_audit_and_application/day10_candidate_validation_comparison.csv)
- [Model Selection Record](../experiments/final_reproducibility_audit_and_application/day10_application_model_selection.json)
- [Final Project Summary](../experiments/final_reproducibility_audit_and_application/day10_final_project_summary.json)

The actual selected research day, architecture and measured validation performance are recorded in these artifacts.

---

## Model Restoration

### Required Files

The application restores the trained model using:

    models/day10_application_model.json

And:

    application/application_config.json

The configuration identifies the model implementation and expected checkpoint fingerprint.

### Supported Model Implementations

| Historical Origin | Model Class |
|---|---|
| Day 7 | NeuralNetwork |
| Day 8 | RegularizedNetwork |

### Restoration Pipeline

    Read application configuration
                  |
                  v
    Read model checkpoint bytes
                  |
                  v
    Calculate SHA-256 fingerprint
                  |
                  v
    Compare recorded fingerprint
                  |
                  v
    Decode checkpoint
                  |
                  v
    Select compatible model class
                  |
                  v
    Restore trained parameters
                  |
                  v
    Verify architecture
                  |
                  v
    Verify parameter count
                  |
                  v
    Model ready for inference

### Model Restoration Function

The application inference module provides:

    load_application_model(
        checkpoint_path,
        configuration_path
    )

The function returns:

    model, configuration

### Programmatic Restoration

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
    ROOT
    / "models"
    / "day10_application_model.json"
)

config_path = (
    ROOT
    / "application"
    / "application_config.json"
)

model, configuration = (
    load_application_model(
        model_path,
        config_path
    )
)

print("Model restoration: SUCCESS")

print(
    "Selected research day:",
    configuration.get(
        "selected_research_day"
    )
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

The actual architecture and parameter count depend on the selected checkpoint.

### Restoration Verification

The Day 10 experiments investigate:

- Historical checkpoint identity.
- Correct model class restoration.
- Architecture consistency.
- Parameter accounting.
- Restored probability consistency.
- Individual inference consistency.
- Incorrect fingerprint rejection.

### Restoration Failure

If the checkpoint fingerprint does not match the recorded configuration, the application should reject the checkpoint.

Recover the original verified checkpoint and corresponding configuration.

Do not change the recorded fingerprint merely to bypass verification.

---

## Application Configuration

### Model Configuration File

[application_config.json](application_config.json)

The configuration provides information required for restoring and documenting the selected application model.

Depending on the exported schema, configuration fields include information such as:

| Configuration Information | Purpose |
|---|---|
| Selected research day | Historical model origin |
| Model type | Compatible model implementation |
| Model filename | Selected checkpoint |
| Model SHA-256 | Expected checkpoint identity |
| Architecture | Neural network layer widths |
| Parameter count | Expected trainable parameters |
| Dataset fingerprint | Historical dataset identity |
| Split fingerprint | Historical partition identity |
| Input dimensions | Expected model input |
| Output classes | Supported digit classes |
| Benchmark metrics | Historical model evaluation |
| Upload limits | Application input restrictions |

The original exported JSON file remains the authoritative configuration schema.

### Inspect the Application Configuration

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

print(
    json.dumps(
        configuration,
        indent=2
    )
)
```

This procedure does not modify the configuration.

### Streamlit Runtime Configuration

The Streamlit configuration is stored at:

    .streamlit/config.toml

The Day 10 application configuration includes:

```toml
[server]
maxUploadSize = 5
headless = true

[browser]
gatherUsageStats = false
```

### Configuration Interpretation

| Setting | Purpose |
|---|---|
| maxUploadSize | Configures Streamlit's upload limit |
| headless | Enables headless server execution |
| gatherUsageStats | Disables Streamlit usage statistics |

The image preprocessing module additionally enforces its own file-size and image-pixel limits.

### Exported Configuration Filename

The original Day 10 notebook exports the Streamlit configuration as:

    streamlit_config.toml

During repository publication, this file should be placed at:

    .streamlit/config.toml

The standalone application packaging workflow is intended to preserve the required runtime structure.

### Configuration Modification Policy

The historical application configuration should be preserved when reproducing the original research.

Intentional configuration changes should be documented.

Changing the model checkpoint requires a corresponding verified model configuration.

Do not modify integrity-related fields simply to force an incompatible checkpoint to load.

---

## Programmatic Inference

The application inference engine can be used independently of Streamlit.

The following examples assume execution from the repository root.

### Example 1 — Classify an Uploaded Image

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

image_path = ROOT / "digit.png"

if not image_path.is_file():

    raise FileNotFoundError(
        image_path
    )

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

print("\nClass probabilities:")

for digit, probability in enumerate(
    result["probabilities"]
):

    print(
        f"Digit {digit}: "
        f"{probability:.6f}"
    )
```

Replace digit.png with the path to an existing handwritten digit image.

### Example 2 — Manual Background Polarity

For a dark handwritten digit on white paper:

```python
processed_image = prepare_uploaded_digit(
    original_image,
    polarity="dark_on_light"
)
```

For a light handwritten digit on a dark background:

```python
processed_image = prepare_uploaded_digit(
    original_image,
    polarity="light_on_dark"
)
```

These examples assume original_image has already been loaded.

### Example 3 — Classify an Original MNIST Image

This example requires the original MNIST archive.

Verify the dataset fingerprint using the dataset documentation before historical evaluation.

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
    ROOT / "mnist.npz",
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
```

The original MNIST archive is not required for ordinary uploaded-image application inference.

[Dataset Documentation](../data/README.md)

### Example 4 — Verify Prediction Structure

After executing an inference example:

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

### Example 5 — Save the Prepared Digit

After executing the uploaded-image inference example:

```python
from PIL import Image

Image.fromarray(
    processed_image
).save(
    "processed_digit.png"
)

print("Prepared image saved.")
```

The saved image can be inspected independently of the Streamlit interface.

### Example 6 — Visualize the Prepared Digit

Install Matplotlib if necessary.

```bash
python -m pip install matplotlib
```

After executing the uploaded-image inference example:

```python
import matplotlib.pyplot as plt

plt.figure(
    figsize=(4, 4)
)

plt.imshow(
    processed_image,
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

### Example 7 — Visualize Class Probabilities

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
    "Handwritten Digit Classification"
)

plt.show()
```

### Example 8 — Save Prediction Results

```python
import json
from pathlib import Path

output_path = Path(
    "prediction_result.json"
)

output_path.write_text(
    json.dumps(
        result,
        indent=2
    ),
    encoding="utf-8"
)

print(
    "Prediction saved:",
    output_path
)
```

This optional example saves the prediction results locally.

It is not required for normal application operation.

### Prediction Output Structure

The inference function returns a dictionary containing:

| Field | Description |
|---|---|
| predicted_digit | Predicted integer digit |
| confidence | Maximum predicted probability |
| probabilities | Ten class probabilities |

Conceptual output:

    {
        "predicted_digit": integer,
        "confidence": float,
        "probabilities": list of 10 floats
    }

This illustrates the output structure rather than an actual measured prediction.

---

## Application Verification

The Day 10 research milestone investigates the functionality and numerical consistency of the final application.

### Verification Overview

| Verification | Scope |
|---|---|
| Historical model candidates | 2 |
| Historical source modules | 17 |
| New application source modules | 2 |
| Total reusable source modules | 19 |
| Restored probability comparison | 256 samples |
| Image preprocessing checks | 5 |
| Invalid input checks | 10 |
| Individual inference consistency | 100 samples |
| Transformed-image inference | 10 samples |
| Standalone inference | Fresh Python process |
| Streamlit startup | Automated smoke test |
| Fingerprint rejection | Incorrect expected fingerprint |
| Inference timing trials | 30 |
| Final research integrity checks | 33 |
| Final research artifact hashes | 69 |

These figures describe the Day 10 verification inventory.

The original execution-generated audit records remain authoritative.

### Image Preprocessing Verification

The preprocessing experiments investigate:

1. Expected output dimensions.
2. Expected output data type.
3. Foreground preservation.
4. Background polarity consistency.
5. Preservation of valid MNIST-compatible images.

### Invalid Input Verification

The research investigates rejection of:

| Test | Expected Behaviour |
|---|---|
| Empty upload | Reject |
| Invalid image bytes | Reject |
| Oversized upload | Reject |
| Blank white image | Reject |
| Blank black image | Reject |
| Invalid image object | Reject |
| Incorrect MNIST dimensions | Reject |
| Invalid pixel range | Reject |
| Nonfinite pixel values | Reject |
| Invalid polarity setting | Reject |

### Individual Inference Consistency

One hundred MNIST samples are selected for individual inference verification.

The sample collection includes ten examples from each digit class.

The individual application predictions are compared against previously evaluated reference predictions.

The experiment verifies inference consistency.

It does not require every evaluated digit to be classified correctly.

### Transformed-Image Inference

Ten MNIST samples are transformed into enlarged images with altered background polarity.

These images are processed through the application upload pipeline.

The experiment investigates whether the application produces valid prediction outputs.

The transformed samples are derived from MNIST and do not constitute an independent real-world handwriting benchmark.

### Standalone Inference Verification

The exported application inference implementation is executed in a fresh Python process.

This investigates whether the application can operate independently of the original notebook's in-memory variables.

### Streamlit Startup Verification

The automated Streamlit startup test investigates:

- Successful application initialization.
- Absence of startup exceptions.
- Absence of rendered startup errors.
- Expected application title.

The startup test does not establish complete browser interaction coverage.

### Checkpoint Fingerprint Rejection

The research supplies an incorrect expected model fingerprint.

The application is expected to reject the mismatched checkpoint configuration.

This investigates whether the model restoration integrity check operates as intended.

### Historical Metric Reproduction

The Day 7 and Day 8 candidate models are restored and evaluated using the historical official MNIST test partition.

The reproduction experiment investigates:

- Test accuracy.
- Test cross-entropy.
- Macro F1.

The selected application model is evaluated using the original 10,000-image official test partition.

### Verification Evidence

| Artifact | Purpose |
|---|---|
| [Image Preprocessing Tests](../experiments/final_reproducibility_audit_and_application/day10_image_preprocessing_tests.csv) | Image preparation verification |
| [Invalid Input Tests](../experiments/final_reproducibility_audit_and_application/day10_invalid_application_input_tests.csv) | Input rejection verification |
| [Model Restoration](../experiments/final_reproducibility_audit_and_application/day10_application_model_restoration.csv) | Checkpoint restoration |
| [Individual Inference](../experiments/final_reproducibility_audit_and_application/day10_individual_inference_verification.csv) | Prediction consistency |
| [Uploaded Image Tests](../experiments/final_reproducibility_audit_and_application/day10_uploaded_image_inference_tests.csv) | Transformed-image inference |
| [Standalone Inference](../experiments/final_reproducibility_audit_and_application/day10_standalone_inference_test.csv) | Independent execution |
| [Streamlit Test](../experiments/final_reproducibility_audit_and_application/day10_streamlit_application_test.csv) | Startup verification |
| [Fingerprint Rejection](../experiments/final_reproducibility_audit_and_application/day10_model_fingerprint_rejection_test.csv) | Checkpoint integrity |
| [Final Integrity Audit](../experiments/final_reproducibility_audit_and_application/day10_final_integrity_audit.csv) | Consolidated verification |

---

## Computational Performance

### Benchmark Objective

The application inference benchmark investigates the time required to classify an individual prepared digit using the restored NumPy neural network.

### Benchmark Configuration

| Property | Value |
|---|---|
| Device | CPU |
| Input | One prepared MNIST image |
| Warm-up iterations | 5 |
| Recorded repetitions | 30 |
| Timing method | perf_counter |
| Inference implementation | NumPy |

### Benchmark Measurements

The recorded timing measurements support calculation of:

- Minimum latency.
- Maximum latency.
- Mean latency.
- Median latency.
- Latency variability.

### Application Inference Latency

![Application Inference Latency](../figures/day10_application_inference_latency.png)

### Reproduce an Individual Inference Benchmark

After restoring the model and preparing an image:

```python
import time
import numpy as np

WARMUP = 5
REPETITIONS = 30

for _ in range(WARMUP):

    classify_digit(
        model,
        processed_image
    )

latencies_ms = []

for _ in range(REPETITIONS):

    start = time.perf_counter()

    classify_digit(
        model,
        processed_image
    )

    elapsed_ms = (
        time.perf_counter() - start
    ) * 1000

    latencies_ms.append(
        elapsed_ms
    )

latencies_ms = np.asarray(
    latencies_ms,
    dtype=np.float64
)

assert np.isfinite(
    latencies_ms
).all()

assert np.all(
    latencies_ms > 0
)

print(
    "Repetitions:",
    len(latencies_ms)
)

print(
    "Mean latency:",
    f"{latencies_ms.mean():.4f} ms"
)

print(
    "Median latency:",
    f"{np.median(latencies_ms):.4f} ms"
)

print(
    "Minimum latency:",
    f"{latencies_ms.min():.4f} ms"
)

print(
    "Maximum latency:",
    f"{latencies_ms.max():.4f} ms"
)
```

### Benchmark Scope

This example measures the individual classification function.

It does not measure:

- Application startup.
- Model loading.
- Browser rendering.
- File upload transmission.
- Public hosting latency.
- Complete uploaded-image preprocessing.

### Authoritative Performance Results

[Application Inference Latency Records](../experiments/final_reproducibility_audit_and_application/day10_application_inference_latency.csv)

[Final Project Summary](../experiments/final_reproducibility_audit_and_application/day10_final_project_summary.json)

Actual measured latency depends on the execution environment.

The project does not claim universal inference performance across all hardware.

---

## Research Visualizations

### 1. Application Model Selection

![Application Model Selection](../figures/day10_model_selection_comparison.png)

Illustrates validation-based comparison of the two historical application candidates.

### 2. Historical Metric Reproduction

![Historical Metric Reproduction](../figures/day10_historical_metric_reproduction.png)

Documents the comparison between historical benchmark results and restored model results.

### 3. Final Classification Performance

![Final Confusion Matrix](../figures/day10_final_confusion_matrix.png)

Presents classification behaviour across the official MNIST test partition.

### 4. Per-Class Performance

![Final Per-Class Performance](../figures/day10_final_per_class_performance.png)

Illustrates digit-specific precision, recall and F1 scores.

### 5. Individual Digit Predictions

![Application Digit Predictions](../figures/day10_application_digit_predictions.png)

Demonstrates individual predictions generated by the restored application model.

### 6. Image Preprocessing

![Application Preprocessing Pipeline](../figures/day10_application_preprocessing_pipeline.png)

Illustrates transformation of handwritten digit inputs into MNIST-compatible images.

### 7. Probability Distribution

![Application Probability Distribution](../figures/day10_application_probability_distribution.png)

Demonstrates the model's predicted probability distribution across ten digit classes.

### 8. Inference Performance

![Application Inference Latency](../figures/day10_application_inference_latency.png)

Documents recorded individual inference timing measurements.

### Visualization Interpretation

The figures are generated from the corresponding experimental outputs.

They are not substitutes for the underlying numerical records.

The individual digit examples primarily originate from MNIST and should not be interpreted as independent external handwriting evaluation.

[Complete Figure Documentation](../figures/README.md)

---

## Application Integrity Verification

### SHA-256 Checkpoint Verification

The application uses SHA-256 fingerprints to establish whether the restored checkpoint matches its recorded reference.

The model fingerprint is recorded in the application configuration.

### Verify the Application Checkpoint

```python
import hashlib
import json
from pathlib import Path

ROOT = Path.cwd()

model_path = (
    ROOT
    / "models"
    / "day10_application_model.json"
)

config_path = (
    ROOT
    / "application"
    / "application_config.json"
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

expected_hash = str(
    configuration["model_sha256"]
).lower()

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
        "Application model fingerprint mismatch."
    )

print("Model checkpoint identity: VERIFIED")
```

### Verify Source Module Integrity

The final source inventory contains the recorded fingerprints of nineteen reusable Python modules.

```python
import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path.cwd()

inventory_path = (
    ROOT
    / "experiments"
    / "final_reproducibility_audit_and_application"
    / "day10_final_source_inventory.csv"
)

inventory = pd.read_csv(
    inventory_path
)

assert len(inventory) == 19

assert inventory["filename"].is_unique

failed = []

for row in inventory.itertuples(
    index=False
):

    path = (
        ROOT
        / "src"
        / row.filename
    )

    if not path.is_file():

        failed.append(
            f"Missing: {row.filename}"
        )

        continue

    actual_hash = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    if actual_hash != str(
        row.sha256
    ).lower():

        failed.append(
            f"Hash mismatch: {row.filename}"
        )

if failed:

    raise RuntimeError(
        "\n".join(failed)
    )

print("Verified source modules:", len(inventory))

print("Source integrity: PASS")
```

### Integrity Interpretation

A matching fingerprint establishes file identity relative to the recorded reference.

It does not independently establish:

- Scientific correctness.
- Model accuracy.
- Complete software security.
- Absence of implementation defects.
- Authenticity of an untrusted reference manifest.
- Generalization to external handwriting.

### Historical Artifact Preservation

The original research archives should be retained when exact historical file identity is required.

Intentional application improvements may produce new fingerprints.

Such changes should be documented rather than concealed by replacing historical verification records.

### Relevant Integrity Records

- [Final Source Inventory](../experiments/final_reproducibility_audit_and_application/day10_final_source_inventory.csv)
- [Artifact Integrity Manifest](../experiments/final_reproducibility_audit_and_application/artifact_integrity_manifest.csv)
- [Final Integrity Audit](../experiments/final_reproducibility_audit_and_application/day10_final_integrity_audit.csv)
- [Experiment Completion Record](../experiments/final_reproducibility_audit_and_application/experiment_complete.json)

---

## Application Model Card

### Model Details

| Property | Description |
|---|---|
| Model name | NeuralNetwork-FromScratch Digit Classifier |
| Developer | Darma |
| Model family | Fully connected neural network |
| Implementation | NumPy |
| Training dataset | MNIST |
| Training samples | 55,000 |
| Validation samples | 5,000 |
| Official test samples | 10,000 |
| Input | 784 normalized grayscale features |
| Output | Ten class probabilities |
| Supported classes | Digits 0–9 |
| Checkpoint format | JSON |
| Model origin | Validation-selected Day 7 or Day 8 checkpoint |
| Model selection criterion | Validation cross-entropy |
| Execution device | CPU |
| User interface | Streamlit |

### Intended Use

The application is intended for:

- Educational AI demonstrations.
- Handwritten digit classification experiments.
- Neural network implementation studies.
- Independent AI learning portfolios.
- Scientific computing demonstrations.
- Reproducible model restoration.
- Practical NumPy inference.

### Out-of-Scope Use

The application is not intended for:

- High-stakes automated decisions.
- Financial document processing.
- Medical decision-making.
- Identity verification.
- General document recognition.
- Safety-critical classification.
- Production-grade automated document analysis.

### Evaluation Evidence

The final model is evaluated using:

- Classification accuracy.
- Cross-entropy.
- Macro F1.
- Weighted F1.
- Per-class precision.
- Per-class recall.
- Per-class F1.
- Confusion matrix.

The actual measured results are preserved in:

[Final Test Metrics](../experiments/final_reproducibility_audit_and_application/day10_final_test_metrics.csv)

[Final Project Summary](../experiments/final_reproducibility_audit_and_application/day10_final_project_summary.json)

No state-of-the-art performance claim is made.

---

## Troubleshooting

### 1. Python Command Not Found

#### Example

    python is not recognized

#### Possible Cause

Python is not installed or is unavailable through the system PATH.

#### Resolution

Install a compatible Python version.

On Windows, try:

```powershell
py --version
```

On Linux or macOS, try:

```bash
python3 --version
```

---

### 2. Requirements File Not Found

#### Example

    ERROR: Could not open requirements file:
    No such file or directory: 'requirements.txt'

#### Possible Cause

The terminal is not opened in the repository root, or the required file is missing.

#### Resolution

On Windows:

```powershell
Get-Location
Get-ChildItem
```

On Linux or macOS:

```bash
pwd
ls
```

Locate the directory containing requirements.txt.

Navigate to that directory before installing dependencies.

---

### 3. Python Syntax Error When Launching Streamlit

#### Example

    SyntaxError: invalid syntax

#### Possible Cause

A terminal command was pasted directly into a Python notebook cell.

#### Resolution

Run the following command in a terminal:

```bash
python -m streamlit run application/app.py
```

For Google Colab, follow the original Day 10 notebook's automated application verification workflow.

---

### 4. Streamlit Module Not Found

#### Example

    No module named streamlit

#### Possible Cause

Streamlit is not installed in the active Python environment.

#### Resolution

Install the application dependencies using the same Python executable used to launch the application.

Windows:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Linux or macOS:

```bash
.venv/bin/python -m pip install -r requirements.txt
```

---

### 5. PowerShell Script Execution Disabled

#### Possible Cause

PowerShell restricts virtual environment activation scripts.

#### Resolution

Activation is not required when using the virtual environment's Python executable directly.

```powershell
.\.venv\Scripts\python.exe -m streamlit run application/app.py
```

---

### 6. Application File Not Found

#### Example

    File does not exist: application/app.py

#### Possible Cause

The application is being launched from an incorrect directory.

#### Resolution

Verify that the repository contains:

    application/app.py

Launch the application from the repository root.

---

### 7. Source Module Not Found

#### Example

    ModuleNotFoundError: No module named 'network'

#### Possible Cause

The source directory is missing or unavailable through the Python import path.

#### Resolution

Verify that the src directory contains the original reusable source modules.

For programmatic inference:

```python
import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path("src").resolve())
)
```

---

### 8. Model Checkpoint Not Found

#### Possible Cause

The final application model is missing.

#### Resolution

Verify that the following file exists:

    models/day10_application_model.json

Recover the original checkpoint from the Day 10 application archive or research exports.

---

### 9. Application Configuration Not Found

#### Possible Cause

The application configuration is missing or incorrectly named.

#### Resolution

Verify the existence of:

    application/application_config.json

Restore the original configuration associated with the selected application checkpoint.

---

### 10. Model Fingerprint Mismatch

#### Possible Cause

The model checkpoint differs from the file identified by the application configuration.

#### Resolution

Recover the original verified checkpoint and corresponding configuration.

Compare the checkpoint against the historical artifact manifest.

Do not replace the recorded fingerprint merely to bypass verification.

---

### 11. Architecture or Parameter Count Mismatch

#### Possible Cause

The model checkpoint, configuration and source implementation are incompatible.

#### Resolution

Restore the original compatible source modules and model checkpoint.

Verify the architecture recorded in application_config.json.

---

### 12. Invalid JSON Checkpoint

#### Possible Cause

The model file is incomplete, corrupted or incorrectly modified.

#### Resolution

Download or recover the original checkpoint again.

Verify its SHA-256 fingerprint before attempting restoration.

---

### 13. Unsupported Image Format

#### Possible Cause

The uploaded file is not encoded as a supported PNG or JPEG image.

#### Resolution

Convert the image to a valid PNG or JPEG file.

Changing the filename extension alone does not convert the image encoding.

---

### 14. Image Upload Too Large

#### Possible Cause

The uploaded image exceeds the configured file-size or image-pixel limit.

#### Resolution

Resize or compress the image.

Keep the file within the documented upload limits.

---

### 15. Blank Image Rejected

#### Possible Cause

The preprocessing module cannot identify sufficient foreground contrast.

#### Resolution

Use a clearly visible handwritten digit.

Improve the contrast between the digit and background.

---

### 16. Processed Digit Appears Inverted

#### Possible Cause

Automatic background polarity estimation is incorrect.

#### Resolution

Select the appropriate manual polarity:

- Dark on light.
- Light on dark.

Inspect the processed image again.

---

### 17. Processed Digit Appears Cropped

#### Possible Cause

The original image is already cropped too closely, or foreground detection has removed weak strokes.

#### Resolution

Capture the complete digit with a small surrounding margin.

Improve image contrast and lighting.

---

### 18. Incorrect Digit Prediction

#### Possible Causes

- Unusual handwriting.
- Weak or incomplete strokes.
- Complex background.
- Incorrect polarity.
- Rotation.
- Image preprocessing limitations.
- Differences between uploaded handwriting and MNIST.

#### Resolution

Improve image quality and inspect the prepared digit.

Try a clearer handwritten example.

The model may still misclassify valid inputs.

---

### 19. High Confidence but Incorrect Prediction

#### Explanation

The maximum softmax probability is not necessarily a calibrated estimate of prediction correctness.

A model can be highly confident and incorrect.

#### Resolution

Treat confidence as a model output rather than a guarantee.

Do not rely on the application for consequential decisions.

---

### 20. Port 8501 Already in Use

#### Possible Cause

Another application is using the default Streamlit port.

#### Resolution

Launch Streamlit using another available port.

Windows:

```powershell
.\.venv\Scripts\python.exe -m streamlit run application/app.py --server.port 8502
```

Linux or macOS:

```bash
.venv/bin/python -m streamlit run application/app.py --server.port 8502
```

Open:

http://localhost:8502

---

### 21. Browser Cannot Connect

#### Possible Causes

- Streamlit is not running.
- The application terminated.
- An incorrect port was entered.
- Local networking restrictions.
- The application is running in a remote notebook environment.

#### Resolution

Inspect the terminal output.

Open the local URL reported by Streamlit.

For remote notebook execution, localhost refers to the remote runtime rather than the user's computer.

---

### 22. Application Runs Slowly

#### Possible Causes

- Limited available CPU resources.
- Insufficient available memory.
- Other running applications.
- Numerical library configuration.
- Initial model restoration overhead.

#### Resolution

Close unnecessary applications and allow model initialization to complete.

Measured inference performance may vary across environments.

---

### 23. PyTorch Is Not Installed

PyTorch is not required for the final NumPy application.

It is only required when reproducing the independent Day 9 reference experiments.

If application startup unexpectedly requires PyTorch, investigate the imported modules and confirm that the original standalone application structure has been preserved.

---

### 24. MNIST Dataset Not Found

The original MNIST archive is not required for ordinary uploaded-image inference.

It is required for historical benchmark reproduction and examples that explicitly load MNIST images.

Consult:

[Dataset Documentation](../data/README.md)

---

## Security and Privacy Considerations

### Educational Application

The application is designed for educational and research demonstrations.

It has not undergone comprehensive production security assessment.

### Local Execution

The recommended application workflow runs Streamlit locally.

Users should avoid exposing the application publicly without reviewing its security, privacy and deployment requirements.

### Uploaded Images

Users should upload only images necessary for digit classification.

Avoid uploading:

- Personal identification documents.
- Financial records.
- Medical documents.
- Confidential business documents.
- Images containing unnecessary personal information.

### Input Validation

The application implements selected input validation controls, including:

- Supported image format checks.
- Upload size restrictions.
- Image pixel-count restrictions.
- Blank image rejection.
- Pixel-range validation.
- Nonfinite value rejection.

These controls reduce specific input-handling risks but do not establish complete protection against malicious files.

### Model Checkpoint Integrity

SHA-256 verification helps detect differences between the supplied checkpoint and its recorded reference.

The checkpoint and its configuration should be obtained from a trusted source.

### JSON Serialization

The final application uses a JSON model checkpoint.

JSON does not require arbitrary Python object deserialization in the same manner as pickle-based checkpoints.

However, untrusted JSON can still cause resource consumption or application errors.

### Dependency Security

Install application dependencies from trusted package sources.

Review dependency versions before publicly deploying the application.

### Usage Statistics

The Streamlit configuration disables Streamlit usage statistics through:

    gatherUsageStats = false

This setting alone does not establish a comprehensive privacy guarantee for every dependency, deployment environment or hosting provider.

### Public Deployment

Before public deployment, additional investigation should address:

- Authentication requirements.
- Network security.
- Upload handling.
- Dependency vulnerabilities.
- Resource consumption.
- Rate limiting.
- Logging.
- Data retention.
- Hosting-provider privacy policies.

The completed research does not establish production deployment readiness.

---

## Application Limitations

### 1. Restricted Classification Task

The model predicts one of ten handwritten digit classes.

It does not recognize words, sentences or complete documents.

### 2. Single-Digit Recognition

The application expects one digit per image.

Multiple digits may produce unpredictable classification results.

### 3. Fully Connected Architecture

The principal neural network uses dense layers.

It does not explicitly exploit spatial image structure through convolutional operations.

### 4. Limited Image Resolution

The model operates on 28 × 28 grayscale images.

Fine-grained visual information may be lost during preprocessing.

### 5. Dataset Distribution

MNIST represents a relatively controlled handwritten digit benchmark.

User-provided photographs may differ substantially from the training data.

### 6. External Handwriting Evaluation

The completed research does not include a large independent collection of newly captured handwriting.

MNIST benchmark performance does not establish equivalent real-world accuracy.

### 7. Background Complexity

Complex backgrounds, shadows and overlapping objects may reduce preprocessing quality.

### 8. Rotation Sensitivity

The application does not implement comprehensive automatic digit rotation correction.

Unusual orientations may reduce classification accuracy.

### 9. Foreground Detection

Intensity-based foreground detection may fail when the digit has insufficient contrast.

### 10. Out-of-Distribution Inputs

The neural network may assign a digit class to an unrelated image.

The application does not implement comprehensive non-digit detection.

### 11. Confidence Calibration

High predicted probability does not guarantee correct classification.

### 12. Limited Hyperparameter Search

The final model originates from a limited historical hyperparameter investigation.

The selected model is not claimed to be globally optimal.

### 13. Limited Random Seed Coverage

The principal experiments use a fixed random seed.

Comprehensive multi-seed statistical robustness has not been established.

### 14. Repeated Benchmark Evaluation

The official MNIST test partition is evaluated across multiple research milestones.

It should not be interpreted as a completely untouched final benchmark for the entire research programme.

### 15. Computational Performance

Inference timing depends on hardware, software configuration and runtime conditions.

### 16. Application Testing Coverage

Automated preprocessing, inference and startup tests establish specific aspects of functionality.

They do not establish complete browser interaction coverage.

### 17. Historical Checkpoint Compatibility

Model restoration depends on compatible source implementations and checkpoint schemas.

Uncontrolled source modifications may prevent historical restoration.

### 18. Deployment Scope

The application is a standalone educational research demonstration.

It is not presented as a production-grade recognition service.

---

## Future Development

Potential application extensions include:

### User Interface

- Interactive handwritten digit drawing canvas.
- Improved application layout.
- Expanded accessibility support.
- Mobile-friendly interaction.
- Interactive probability visualization.
- Side-by-side preprocessing comparisons.

### Image Preprocessing

- Adaptive foreground thresholding.
- Improved background segmentation.
- Center-of-mass digit alignment.
- Rotation correction.
- Noise reduction.
- Contrast enhancement.
- Stroke thickness normalization.

### Neural Network Architecture

- Convolutional neural networks from scratch.
- Alternative activation functions.
- Batch normalization.
- Parameter-efficient architectures.
- Additional regularization strategies.

### Recognition Capabilities

- Multi-digit recognition.
- Handwritten letter recognition.
- Extended character classification.
- Independent external handwriting evaluation.
- Out-of-distribution detection.

### Model Reliability

- Confidence calibration.
- Uncertainty estimation.
- Multi-seed model evaluation.
- Expanded robustness experiments.
- Independent final holdout evaluation.

### Computational Efficiency

- Float32 inference.
- Model quantization.
- Model compression.
- Memory profiling.
- Batch inference.
- Alternative serialization formats.

### Software Engineering

- Dedicated automated test suite.
- Continuous integration.
- Versioned model configuration.
- Formal Python package structure.
- Expanded type annotations.
- Improved error reporting.
- Automated deployment checks.

### Deployment

- Public demonstration hosting.
- Containerized application packaging.
- Dependency security review.
- Resource usage controls.
- Privacy documentation.
- Expanded browser interaction testing.

These are proposed future development directions rather than completed application features.

---

## Research Reproducibility

The final application is supported by the complete ten-day research programme.

The original notebooks preserve the mathematical implementation, experimental configurations, training procedures and verification workflows.

### Reproducing the Complete Research

Execute the research notebooks sequentially from Day 1 to Day 10.

Later milestones recover historical source modules, dataset manifests and trained checkpoints.

### Reproducing Only the Application

To reproduce ordinary application inference:

1. Obtain the complete application files.
2. Install the pinned dependencies.
3. Restore the verified application checkpoint.
4. Verify the model configuration.
5. Launch the Streamlit interface.
6. Upload a valid handwritten digit image.
7. Inspect the prediction results.

Repeating the complete historical training programme is not required.

### Research Evidence

| Resource | Description |
|---|---|
| [Day 10 Notebook](../notebooks/10_final_reproducibility_audit_and_application.ipynb) | Final application implementation and verification |
| [Day 10 Experiments](../experiments/final_reproducibility_audit_and_application/) | Experimental application evidence |
| [Final Project Summary](../experiments/final_reproducibility_audit_and_application/day10_final_project_summary.json) | Consolidated measured results |
| [Final Integrity Audit](../experiments/final_reproducibility_audit_and_application/day10_final_integrity_audit.csv) | Automated verification |
| [Research Conclusion](../experiments/final_reproducibility_audit_and_application/notebook_conclusion.md) | Final research interpretation |
| [Application Checkpoint](../models/day10_application_model.json) | Selected trained model |
| [Source Documentation](../src/README.md) | Reusable implementation details |

---

## Related Project Documentation

| Documentation | Description |
|---|---|
| [Main Project README](../README.md) | Complete research overview |
| [Dataset Documentation](../data/README.md) | Dataset provenance and experimental partitions |
| [Experimental Documentation](../experiments/README.md) | Research methodology and experimental evidence |
| [Research Figures](../figures/README.md) | Research visualization documentation |
| [Model Documentation](../models/README.md) | Model architectures and checkpoint restoration |
| [Source Documentation](../src/README.md) | Nineteen reusable Python modules |
| [Notebook Documentation](../notebooks/README.md) | Sequential research execution |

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

### Streamlit Documentation

https://docs.streamlit.io/

### NumPy Documentation

https://numpy.org/doc/

### Pillow Documentation

https://pillow.readthedocs.io/

### Pandas Documentation

https://pandas.pydata.org/docs/

### Python Documentation

https://docs.python.org/3/

### Python Virtual Environments

https://docs.python.org/3/library/venv.html

### Python Hashlib Documentation

https://docs.python.org/3/library/hashlib.html

---

## Research Transparency

AI-assisted development and debugging were used during the research workflow.

The application is supported by execution-generated experimental results, trained checkpoints, numerical verification records and historical artifact manifests.

The project emphasizes mathematical understanding, transparent implementation and reproducible experimentation.

The application does not claim state-of-the-art handwritten digit recognition performance.

Its reported behaviour should be interpreted within the documented experimental conditions and limitations.

---

## Author

**Darma**

Independent AI learner and aspiring artificial intelligence researcher.

### Research Interests

- Artificial intelligence.
- Machine learning.
- Deep learning.
- Neural network mathematics.
- Computer vision.
- Numerical optimization.
- Natural language processing.
- Scientific computing.
- Software engineering.
- Reproducible artificial intelligence research.

### Research Portfolio

NeuralNetwork-FromScratch forms part of an independent artificial intelligence learning and research portfolio.

The project complements HausaBridge, a Hausa–English machine translation research project investigating low-resource natural language processing.

Together, these projects explore mathematical foundations, machine learning implementation, controlled experimentation, numerical verification and practical artificial intelligence applications.

---

## Acknowledgments

This application acknowledges the researchers and open-source communities responsible for the mathematical foundations, benchmark datasets and software libraries used throughout the research programme.

Special acknowledgment is given to:

- The MNIST dataset creators.
- The NumPy development community.
- The Streamlit development community.
- The Pillow development community.
- The PyTorch development community.
- Researchers contributing to neural network optimization and regularization.
- The broader open-source scientific computing community.

---

## License

See the repository's [LICENSE](../LICENSE) file for applicable project licensing terms.

Third-party datasets, software libraries and referenced research materials remain subject to their respective licenses and usage conditions.

---

## Application Status

**Completed — Day 10**

**Supporting Research Programme — Days 1–10**

The completed application includes:

- Interactive Streamlit interface.
- PNG and JPEG image uploads.
- Uploaded-image validation.
- Automatic background polarity estimation.
- Manual background polarity selection.
- Grayscale conversion.
- Foreground cropping.
- Proportional resizing.
- MNIST-compatible image preparation.
- Verified historical model restoration.
- SHA-256 checkpoint verification.
- Standalone NumPy inference.
- Single-digit classification.
- Prediction confidence.
- Ten-class probability visualization.
- Invalid input verification.
- Individual inference consistency testing.
- Transformed-image inference testing.
- Standalone execution verification.
- Streamlit startup verification.
- Computational performance benchmarking.
- Application installation documentation.
- Troubleshooting documentation.
- Research limitation documentation.

### Final Application Research Inventory

| Component | Count |
|---|---:|
| Supporting research milestones | 10 |
| Reusable source modules | 19 |
| Historical candidate models | 2 |
| Supported digit classes | 10 |
| Official MNIST test samples | 10,000 |
| Image preprocessing checks | 5 |
| Invalid input checks | 10 |
| Individual inference consistency checks | 100 |
| Transformed-image inference tests | 10 |
| Inference timing trials | 30 |
| Final research integrity checks | 33 |
| Final research artifact hashes | 69 |

The original experimental records provide the authoritative execution results.

---

## Final Research Statement

The NeuralNetwork-FromScratch Handwritten Digit Recognition Application represents the practical culmination of a progressive investigation into artificial neural networks.

Beginning with elementary mathematical operations, the research develops artificial neurons, multilayer forward propagation, manual backpropagation, optimization algorithms, complete training infrastructure, regularization and independent numerical verification.

The final application demonstrates how a trained neural network implemented directly using NumPy can be restored and used through an interactive software interface.

The principal contribution is an educational artificial intelligence system supported by modular source code, controlled experiments, historical model checkpoints and transparent reproducibility records.

The project provides a foundation for more advanced investigations into deep learning, computer vision, numerical optimization and practical artificial intelligence development.

---

**NeuralNetwork-FromScratch**

*From mathematical foundations to verified neural networks and practical artificial intelligence.*

**Researcher: Darma**
