# Airline-Review-Sentiment-Analysis-Transformer-Based-
Multi-class Sentiment Analysis using DistilBERT and Hugging Face Transformers.
Project Overview

This project builds a **Customer Review Sentiment Analysis System** using a pretrained Transformer model.

Instead of classical machine learning approaches, this project leverages:

- Transfer Learning
- Transformer-based NLP
- Fine-tuning DistilBERT
- GPU acceleration in Google Colab
- Multi-class classification (Negative, Neutral, Positive)

The model is trained on airline customer reviews and predicts sentiment based on review text.



## 🧠 Model Architecture

- **Base Model:** `distilbert-base-uncased`
- **Framework:** Hugging Face Transformers
- **Task:** Multi-class Text Classification
- **Number of Classes:** 3

| Label ID | Sentiment |
|----------|-----------|
| 0        | Negative  |
| 1        | Neutral   |
| 2        | Positive  |



##  Dataset

**File Used:** `Airline_Reviews.csv`

### Dataset Features

| Column | Description |
|--------|------------|
| `Review` | Customer review text |
| `Rating` | Numerical rating (1–10 scale) |



##  Data Preprocessing

###  Select Relevant Columns

```python
df = df[['Review', 'Rating']].dropna()
df = df.rename(columns={'Review': 'text'}
---

## 🏷️ Label Mapping

| Model Output | Sentiment |
|--------------|-----------|
| LABEL_0      | Negative  |
| LABEL_1      | Neutral   |
| LABEL_2      | Positive  |

---

## 🧠 Key Concepts Demonstrated

- Transfer Learning
- Transformer-based NLP
- Multi-class classification
- Tokenization
- Fine-tuning pretrained models
- Dataset preprocessing
- Model serialization
- GPU training in Google Colab



##  Future Improvements

- Add confusion matrix visualization
- Add classification report
- Hyperparameter tuning
- Class imbalance handling
- Resume PDF parsing pipeline
- Web interface (Streamlit)
- REST API (Flask/FastAPI)
- Deployment on Hugging Face Hub



##  Project Workflow Summary

1. Load CSV dataset  
2. Clean and preprocess data  
3. Convert ratings to sentiment labels  
4. Split into train/validation  
5. Tokenize using DistilBERT tokenizer  
6. Fine-tune pretrained model  
7. Evaluate performance  
8. Save trained model  
9. Make predictions  



##  Technologies Used

- Python  
- pandas  
- NumPy  
- scikit-learn  
- Hugging Face Transformers  
- Hugging Face Datasets  
- PyTorch  
- Google Colab (GPU)  


