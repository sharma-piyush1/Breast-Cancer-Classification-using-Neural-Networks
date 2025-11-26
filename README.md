# Breast Cancer Classification using Neural Networks

A fully connected neural network model built using **Keras** with **TensorFlow backend** for classifying breast cancer samples using 30 numerical features.

## Model Architecture
- Input: 30 features (tabular numeric data)
- Flatten Layer to convert input into 1D vector
- 1 Hidden Dense Layer (20 neurons, ReLU activation)
- Output Dense Layer (2 neurons, Sigmoid activation for probability prediction)

## Libraries Used
- TensorFlow
- Keras
- NumPy

## Reproducibility
Random seed is set using:
```python
import tensorflow as tf
tf.random.set_seed(3)
```


This ensures the model produces the same results on every execution.

## Dataset Format

 - Tabular numeric dataset with 30 input columns

 - Target labels: 2 classes (0 = No Cancer, 1 = Cancer) or one-hot encoded

Inference (Single Sample Prediction)

Before passing a single input sample to the model, reshape it to 2D using:
```python
sample.reshape(1, -1)
```
This converts the sample into 1 row with all feature columns auto-adjusted.

## How to Run

- 1. Clone the repo
```bash
git clone <repo-url>
cd <repo-folder>
```
- 2. Install dependencies
```bash
pip install tensorflow numpy
```
- 3. Open the notebook
```bash
jupyter notebook classification_with_NN.ipynb
```

## Results

- The model learns patterns from numeric features using dense layers

- Output is probability-based classification

## Folder Structure
```cpp
├── classification_with_NN.ipynb
├── README.md
├── .gitignore
├── model.h5 (optional saved model)
```
## Results

The neural network achieved strong performance on the breast cancer classification task. Training accuracy reached **96.58%**, while validation accuracy achieved **95.65%**, indicating excellent generalization with minimal overfitting. The final validation loss stabilized around **0.13**, showing efficient learning behavior during training.

## Training Logs Snapshot

Accuracy: 0.9658

Loss: 0.1247

Validation Accuracy: 0.9565

Validation Loss: 0.1307
