import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

st.set_page_config(page_title="CreditWise", page_icon="🏦", layout="wide")

SECTIONS = {
    "👤 Applicant": ["Age", "Gender", "Marital_Status", "Dependents", "Education_Level"],
    "💼 Employment and income": ["Employment_Status", "Employer_Category",
                                "Applicant_Income", "Coapplicant_Income"],
    "🏠 Loan details": ["Loan_Amount", "Loan_Term", "Loan_Purpose", "Property_Area"],
}


@st.cache_resource(show_spinner="Preparing the model...")
def train_model():
    df = pd.read_csv("loan_approval_data.csv").dropna(subset=["Loan_Approved"])
    X = df.drop(columns=["Loan_Approved", "Applicant_ID"])
    y = df["Loan_Approved"]
    numeric = X.select_dtypes(include="number").columns.tolist()
    education = ["Education_Level"]
    categorical = [c for c in X.columns if c not in numeric + education]

    prepare = ColumnTransformer([
        ("num", SimpleImputer(strategy="mean"), numeric),
        ("edu", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OrdinalEncoder()), education),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(drop="first", handle_unknown="ignore")),
         categorical),
    ])
    model = make_pipeline(prepare, StandardScaler(with_mean=False),
                          LogisticRegression())

    # Measure accuracy on data the model has not seen
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)
    accuracy = accuracy_score(y_test, model.fit(X_train, y_train).predict(X_test))

    model.fit(X, y)  # final model uses all the data
    return model, X, numeric, accuracy


model, X, numeric, accuracy = train_model()

with st.sidebar:
    st.header("About")
    st.write("CreditWise estimates whether a loan application is likely "
             "to be approved.")
    st.metric("Test accuracy", f"{accuracy:.0%}")
    st.write("**Model:** Logistic Regression")
    st.write(f"**Records:** {len(X):,}")
    st.caption("Demonstration project. Not for real lending decisions.")

st.title("🏦 CreditWise")
st.markdown("##### Loan approval prediction. Enter the applicant's details below.")

listed = [c for cols in SECTIONS.values() for c in cols]
sections = dict(SECTIONS)
sections["📊 Financial profile"] = [c for c in X.columns if c not in listed]

values = {}
with st.form("applicant"):
    for title, cols in sections.items():
        cols = [c for c in cols if c in X.columns]
        if not cols:
            continue
        st.subheader(title)
        grid = st.columns(3)
        for i, col in enumerate(cols):
            label = col.replace("_", " ")
            box = grid[i % 3]
            if col not in numeric:
                values[col] = box.selectbox(label, sorted(X[col].dropna().unique()))
            elif (X[col].dropna() % 1 == 0).all():  # whole numbers
                values[col] = box.number_input(
                    label, min_value=0, value=int(X[col].median()), step=1)
            else:
                values[col] = box.number_input(
                    label, min_value=0.0, value=float(X[col].median()))
    submitted = st.form_submit_button(
        "Check eligibility", type="primary", width="stretch")

if submitted:
    row = pd.DataFrame([values])
    classes = list(model.classes_)
    chance = model.predict_proba(row)[0][classes.index("Yes")]

    st.divider()
    left, right = st.columns([2, 1])
    if model.predict(row)[0] == "Yes":
        left.success("### ✅ Likely to be approved")
    else:
        left.error("### ❌ Likely to be rejected")
    right.metric("Approval probability", f"{chance:.0%}")
    st.progress(float(chance))
