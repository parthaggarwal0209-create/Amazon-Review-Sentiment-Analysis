Link:- https://amazon-review-sentiment-analysis-9khdjoztuvwxpvtdkbwevx.streamlit.app/

# Sentiment Analysis Streamlit App

## Files
- `app.py`: Streamlit user interface and inference code
- `countVectorizer.pkl`: fitted CountVectorizer
- `scaler.pkl`: fitted MinMaxScaler
- `model_xgb.pkl`: trained XGBoost classifier
- `requirements.txt`: Python dependencies

## Run locally
1. Create and activate a virtual environment.
2. Install dependencies:
   `pip install -r requirements.txt`
3. Start the app:
   `streamlit run app.py`

## Deploy on Streamlit Community Cloud
1. Create a GitHub repository.
2. Upload `app.py`, `requirements.txt`, and all three `.pkl` files.
3. Open https://share.streamlit.io/ and sign in with GitHub.
4. Select **Create app**, choose the repository and branch, and set the main file to `app.py`.
5. Deploy.

The dataset TSV is not required at inference time.

## Important model limitation
The supplied dataset has 2,893 positive and 257 negative labels. A quick evaluation of the supplied model on the supplied dataset showed weak recall for the negative class. Treat this as a demonstration until the model is re-evaluated on a held-out test set and, if needed, retrained with imbalance handling.
