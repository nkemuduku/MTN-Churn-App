# MTN Churn Project

This workspace contains the notebook and Flask app for the MTN customer churn project.

## Project structure

- `MTN CHURN NEW(4).ipynb`: the notebook where data cleaning, feature engineering, training, and deployment artifacts were created
- `model.pkl`: the final notebook deployment artifact, saved as a scikit-learn pipeline
- `random_forest_model.pkl`: a legacy Random Forest artifact from an earlier experiment branch, not used by the Flask app
- `app.py`: Flask app that serves the final pipeline model
- `templates/home.html`: web form for churn prediction

## Notebook structure

The notebook currently has three main phases:

1. Data loading and cleaning
   - Reads the churn CSV
   - Parses `Date of Purchase`
   - Drops unused columns
   - Checks duplicates, missing values, and outliers

2. Exploration and modeling experiments
   - Creates helper features such as `TenureYears`, `ChurnFlag`, and `AvgMonthlySpend`
   - Tests multiple model approaches
   - Saves `random_forest_model.pkl` from an earlier feature-engineered branch

3. Deployment-oriented pipeline
   - Defines a `ColumnTransformer` + `RandomForestClassifier` pipeline
   - Uses these 8 inputs:
     - `Gender`
     - `State`
     - `MTN Device`
     - `Subscription Plan`
     - `Age`
     - `AvgMonthlySpend`
     - `Customer Tenure in months`
     - `Data Usage`
   - Saves the final pipeline to `model.pkl`

## How the Flask app is connected

The app now loads `model.pkl` with `joblib` and sends a pandas DataFrame with the exact notebook deployment columns into the saved pipeline.

This is important because:

- `random_forest_model.pkl` expects 551 transformed columns, which is not suitable for a simple user form
- `model.pkl` already contains preprocessing and is the right artifact for deployment

## Legacy artifact

`random_forest_model.pkl` is not needed for the current deployed app.

Keep it only if you want to:

- compare the older experiment against the final pipeline
- inspect feature importances from that earlier branch
- retrain or reproduce the notebook's intermediate modeling path

If you do not need that history, it is safe to archive or remove `random_forest_model.pkl` from the project.

## Run locally

1. Create or activate your virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start the Flask app:

```bash
python app.py
```

4. Open `http://127.0.0.1:5000`

## Notes

- `model.pkl` was regenerated in the current local environment and the requirements are pinned to match that saved model.
- If you retrain the pipeline in the notebook, save the new `model.pkl` in this workspace to keep the app in sync.
- On Render, make sure the service uses a supported Python version such as `3.11` or the version in `render.yaml`. If Render starts with Python `3.14`, set the `PYTHON_VERSION` environment variable in Render or redeploy using the repo's `render.yaml`.
- `setuptools` is included in `requirements.txt` because Gunicorn may need `pkg_resources` during startup on some Render environments.
