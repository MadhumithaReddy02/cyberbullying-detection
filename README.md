# Cyberbullying Detection Using Deep Learning

Classifies social media text as **bullying** or **not bullying** with a CNN-LSTM model, and compares it with traditional classifiers.

**Team:** Deekonda Akhila, Devandla Sushma, Donga Madhumitha
**Guide:** Ms. G. Anjali, Assistant Professor, CSE

## Tech stack
Python 3.10, TensorFlow/Keras, scikit-learn, NLTK, Streamlit

## How to run
    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt
    python download_data.py
    python train.py
    streamlit run app.py

## Results (20% test split)
| Model | Accuracy | Precision | Recall | F1 (macro) |
|---|---|---|---|---|
| Random Forest | 0.952 | 0.915 | 0.916 | 0.916 |
| CNN-LSTM | 0.948 | 0.889 | 0.948 | 0.915 |
| SVM | 0.948 | 0.908 | 0.908 | 0.908 |
| Decision Tree | 0.946 | 0.900 | 0.909 | 0.905 |
| KNN | 0.891 | 0.834 | 0.744 | 0.777 |
| Naive Bayes | 0.880 | 0.890 | 0.664 | 0.710 |

Numbers can differ slightly between computers.

## Dataset and limitations
Twitter data from Davidson et al. (2017), "Automated Hate Speech Detection and the Problem of Offensive Language".
Hate speech and offensive tweets are treated as "bullying". This is an approximation: the model can miss insults without swear words and can flag friendly swearing. It handles English text only.

## Future work
GRU and transformer models, pretrained embeddings, image and multilingual detection.
