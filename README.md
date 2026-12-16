# CrediLens — Credit Scoring Prediction

A user-facing credit scoring web app built with Python, Streamlit, Plotly and Scikit-learn.

## Run on Windows / VS Code

Open this project folder in VS Code, then run these commands in the terminal:

```powershell
pip install -r requirements.txt
python train_model.py
python -m streamlit run app.py
for live demo:https://credilens-credit-intelligence-studio.netlify.app/
```

The app opens in your browser. Its Home screen follows the supplied CrediLens UI reference: dark fintech styling, left navigation, four information cards, six-field applicant form, and a credit-result gauge.

## Deploy on Streamlit Community Cloud
1. Upload the contents of this project folder to the root of your GitHub repository.
2. In Streamlit Community Cloud, select that repository and branch.
3. Set the main file path to `app.py`.
4. Deploy. If the trained model is not already present, the app automatically runs `train_model.py` on its first launch and saves the model in `models/`.

## Project files
- `app.py` — Streamlit interface
- `train_model.py` — trains Logistic Regression and Random Forest and selects the model with higher ROC-AUC
- `data/credit_data.csv` — synthetic sample data
- `assets/credilens_background.png` — CrediLens background artwork
- `models/` — trained model and evaluation metrics generated after training

## Important
This is a student educational prototype trained on synthetic data. It is not an official credit score or a real lending decision system. Do not enter real sensitive financial or identity information.
