# Toxic prompt detector

Final project for Python Advanced AI Libraries.

The model reads a message that a user sends to a chatbot and says if it is toxic or not.
We use the [lmsys/toxic-chat](https://huggingface.co/datasets/lmsys/toxic-chat) dataset
(config `toxicchat0124`), TF-IDF features and a Logistic Regression model.
The Streamlit app shows the prediction, its probability and a LIME explanation.

## Results on the test set (toxic class)

| Precision | Recall | F1 | Accuracy |
|-----------|--------|------|----------|
| 0.71 | 0.64 | 0.67 | 0.96 |

## Files

- `preprocessing.ipynb`: loading, data checks, cleaning and train/validation/test split
- `model.ipynb`: baseline, Logistic Regression, Linear SVM, tuning with cross-validation, final model
- `explain.ipynb`: LIME explanations and model coefficients
- `text_clean.py`: text cleaning function, used by the notebooks and the app
- `app.py`: Streamlit app
- `models/`: saved pipeline (`toxic_model.joblib`) and `model_info.json`
- `data/`: train, validation and test splits
- `report.pdf`, `presentation.pptx`

## Installation

Python 3.12 or newer (scikit-learn 1.10.0 needs it).

```bash
git clone https://github.com/angelinatheodosi/toxic-chat-ai-libraries.git
cd toxic-chat-ai-libraries
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the app

```bash
streamlit run app.py
```

The app opens at http://localhost:8501. It loads the saved model and does not train anything.

## Run the notebooks

Run them in this order: `preprocessing.ipynb`, `model.ipynb`, `explain.ipynb`.
The first one downloads the dataset from Hugging Face.
