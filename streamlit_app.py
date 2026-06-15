import streamlit as st
import pandas as pd
import sqlite3
import pickle
from pathlib import Path

# -----------------------------
# Page setup
# -----------------------------
st.set_page_config(page_title="Boston House Price Prediction", page_icon="🏠", layout="centered")
st.title("Boston House Price Prediction")

# -----------------------------
# Database connection
# -----------------------------
conn = sqlite3.connect("house_data.db", check_same_thread=False)
cursor = conn.cursor()



# -----------------------------
# Load the trained model
# -----------------------------



MODEL_PATH = Path("house_price_model.pkl")

if not MODEL_PATH.exists():
    st.error("Model file 'house_price_model.pkl' was not found in the current folder.")
    st.stop()

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# -----------------------------
# Boston Housing dataset features
# These are the real input columns used by the classic Boston dataset.
# The target is MEDV, but that is what the model predicts, so it is not an input.
# -----------------------------
boston_feature_labels = {
    "CRIM": "Per capita crime rate by town (CRIM)",
    "ZN": "Residential land zoned for lots over 25,000 sq. ft. (ZN)",
    "INDUS": "Proportion of non-retail business acres per town (INDUS)",
    "CHAS": "Charles River dummy variable (1 = yes, 0 = no) (CHAS)",
    "NOX": "Nitric oxides concentration (NOX)",
    "RM": "Average number of rooms per dwelling (RM)",
    "AGE": "Proportion of owner-occupied units built prior to 1940 (AGE)",
    "DIS": "Weighted distances to five Boston employment centres (DIS)",
    "RAD": "Accessibility to radial highways (RAD)",
    "TAX": "Full-value property-tax rate per $10,000 (TAX)",
    "PTRATIO": "Pupil-teacher ratio by town (PTRATIO)",
    "B": "1000(Bk - 0.63)^2 where Bk is proportion of Black residents (B)",
    "LSTAT": "% lower status of the population (LSTAT)",
}

# -----------------------------
# Get the exact feature order expected by the model
# If the model was trained with a DataFrame, scikit-learn keeps the feature names.
# Otherwise, use the Boston dataset order.
# -----------------------------
if hasattr(model, "feature_names_in_"):
    expected_features = list(model.feature_names_in_)
else:
    expected_features = [
        "CRIM", "ZN", "INDUS", "CHAS", "NOX", "RM", "AGE",
        "DIS", "RAD", "TAX", "PTRATIO", "B", "LSTAT"
    ]

# Show the exact columns the model expects
st.caption("Model input columns:")
st.code(", ".join(expected_features))

# -----------------------------
# Create or fix the predictions table
# The old table may have a different schema, so we check it first.
# If the schema does not match the Boston columns, the table is recreated.
# -----------------------------
def create_or_fix_predictions_table():
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='predictions'")
    table_exists = cursor.fetchone() is not None

    if table_exists:
        cursor.execute("PRAGMA table_info(predictions)")
        existing_cols = [row[1] for row in cursor.fetchall()]

        expected_cols = ["id"] + expected_features + ["predicted_price"]

        # If the table schema is different, remove the old table and create a fresh one
        if existing_cols != expected_cols:
            cursor.execute("DROP TABLE predictions")
            conn.commit()

    # Create the correct table
    column_defs = ["id INTEGER PRIMARY KEY AUTOINCREMENT"]
    for feature in expected_features:
        # REAL works for numeric Boston features
        column_defs.append(f'"{feature}" REAL')
    column_defs.append("predicted_price REAL")

    create_table_sql = f"""
    CREATE TABLE IF NOT EXISTS predictions (
        {", ".join(column_defs)}
    )
    """
    cursor.execute(create_table_sql)
    conn.commit()

create_or_fix_predictions_table()

# -----------------------------
# Helper function for input widgets
# Each feature gets a suitable widget and a human-friendly label.
# -----------------------------
def get_widget_value(feature_name: str):
    label = boston_feature_labels.get(feature_name, feature_name)

    # CHAS is a binary feature, so show it as yes/no and convert it to 1/0
    if feature_name == "CHAS":
        chas_choice = st.selectbox(label, ["No", "Yes"])
        return 1 if chas_choice == "Yes" else 0

    # RAD and TAX are usually whole-number style inputs
    if feature_name in {"RAD", "TAX"}:
        return st.number_input(label, min_value=0, step=1, value=0)

    # Most Boston features are numeric floats
    return st.number_input(label, min_value=0.0, value=0.0, step=0.1, format="%.4f")

# -----------------------------
# Input form
# Using a form keeps the app clean and prevents prediction on every single input change.
# -----------------------------
st.subheader("Enter House Details")

with st.form("prediction_form"):
    input_values = {}
    for feature in expected_features:
        input_values[feature] = get_widget_value(feature)

    submitted = st.form_submit_button("Predict Price")

# -----------------------------
# Predict the house price
# -----------------------------
if submitted:
    try:
        # Build a one-row DataFrame with the exact feature names the model expects
        input_df = pd.DataFrame([input_values], columns=expected_features)

        # Make prediction
        prediction = model.predict(input_df)[0]

        # Save the input row and prediction to SQLite
        placeholders = ", ".join(["?"] * (len(expected_features) + 1))
        column_names = ", ".join([f'"{c}"' for c in expected_features] + ['"predicted_price"'])

        cursor.execute(
            f"INSERT INTO predictions ({column_names}) VALUES ({placeholders})",
            [input_values[col] for col in expected_features] + [float(prediction)]
        )
        conn.commit()

        st.success(f"Predicted House Price: ${prediction:,.2f}")

    except Exception as e:
        st.error(f"Prediction failed: {e}")

# -----------------------------
# Show saved predictions
# -----------------------------
st.subheader("Saved Predictions")

try:
    df = pd.read_sql_query("SELECT * FROM predictions ORDER BY id DESC", conn)
    st.dataframe(df, use_container_width=True)
except Exception as e:
    st.warning(f"Could not load saved predictions: {e}")