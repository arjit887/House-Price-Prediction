# House Price Prediction — Streamlit App

This frontend follows the workflow in `House_Price_Prediction_for_github_2(2).ipynb`.

## Model used
The notebook's XGBoost model had the best recorded test R² score (about 0.8085).
The app recreates that model using the same settings and feature engineering:

- `Bedroom_Ratio = AveBedrms / AveRooms`
- `XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=4, random_state=42)`
- `train_test_split(test_size=0.33, random_state=42)`

## Run locally

1. Open a terminal in this folder.
2. Create and activate a virtual environment (optional but recommended).
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Start Streamlit:

   ```bash
   streamlit run app.py
   ```

The first run downloads the California Housing dataset through scikit-learn, so internet access is required. Streamlit caches the trained model after the first run.

## Important
The California Housing target is measured in units of $100,000. The app multiplies the model output by 100,000 to display an approximate USD value. This is a dataset-based estimate, not a live real-estate valuation.
