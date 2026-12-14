# Task 4 - Transformers: Pipelines, Fine-tuning and Serving

## Description
This project uses DistilBERT for customer support ticket classification.

## Tasks Completed
- DistilBERT tokenizer output
- Sentiment Analysis pipeline
- Named Entity Recognition (NER) pipeline
- Fine-tuning DistilBERT using Trainer API
- Model evaluation using Accuracy and Macro F1
- TF-IDF and DistilBERT comparison
- FastAPI prediction endpoint (`POST /predict`)
- BERT vs GPT comparison

## Technologies Used
- Python
- PyTorch
- Hugging Face Transformers
- Scikit-learn
- Pandas
- FastAPI

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the tokenizer and pipelines:

```bash
py task4.py
```

Train the model:

```bash
py train_model.py
```

Run the comparison:

```bash
py comparison.py
```

Start the API:

```bash
py -m uvicorn api:app --reload
```

Open API documentation:

http://127.0.0.1:8000/docs

## Output Files
- `saved_model/` - Fine-tuned DistilBERT model
- `comparison_table.csv` - Model comparison results
- `api_response.png` - API response screenshot
- `tickets.csv` - Customer support dataset

## Result
Successfully implemented transformer pipelines, DistilBERT fine-tuning, model comparison, and FastAPI serving.
