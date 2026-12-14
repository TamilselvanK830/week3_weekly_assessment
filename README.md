# Week 3 - Deep Learning and NLP Weekly Assessment

## Description
This repository contains four tasks covering Neural Networks, PyTorch, NLP, and Transformers.

## Tasks Completed

### Task 1 - Neural Network Fundamentals
- Implemented neural network using NumPy.
- Activation functions: ReLU, Sigmoid and Softmax.
- Implemented loss functions and backpropagation.
- Compared manual gradients with PyTorch Autograd.
- Visualized loss curves.

### Task 2 - PyTorch Training Pipeline
- Created a custom Dataset and DataLoader.
- Built an MLP model using PyTorch.
- Implemented model training and validation.
- Used early stopping.
- Saved and loaded model weights.
- Compared results with Logistic Regression.

### Task 3 - Classical NLP Baseline and Embeddings
- Created a customer support ticket dataset.
- Performed text preprocessing.
- Implemented TF-IDF with Logistic Regression.
- Evaluated Accuracy, Macro F1 and Confusion Matrix.
- Trained Word2Vec embeddings using PyTorch.
- Compared TF-IDF and Word2Vec sentence embeddings.

### Task 4 - Transformers: Pipelines, Fine-tuning and Serving
- Explored DistilBERT tokenization.
- Implemented Sentiment Analysis and NER pipelines.
- Fine-tuned DistilBERT using Trainer API.
- Compared TF-IDF and DistilBERT.
- Created a FastAPI prediction endpoint.
- Studied BERT and GPT architectures.

## Technologies Used
- Python
- NumPy
- Pandas
- Scikit-learn
- PyTorch
- Hugging Face Transformers
- NLP
- FastAPI

## How to Run
Navigate to the required task folder and run the Python files:

```bash
py task1.py
py task2.py
py task3.py
py task4.py
```

Run the Task 4 API:

```bash
py -m uvicorn api:app --reload
```

API documentation:

http://127.0.0.1:8000/docs

## Conclusion
Successfully completed all four tasks covering Deep Learning, PyTorch, NLP, Transformers, model evaluation and API deployment.
