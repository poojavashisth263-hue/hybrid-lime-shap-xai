import streamlit as st
import numpy as np
import pandas as pd
import joblib
import shap
import lime.lime_tabular
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from scipy.stats import spearmanr

st.set_page_config(page_title="Hybrid LIME-SHAP XAI Dashboard", layout="wide")

@st.cache_resource
def load_artifacts():
    model = joblib.load("xgb_model.pkl")
    bundle = joblib.load("data_bundle.pkl")
    return model, bundle

model, bundle = load_artifacts()
X_train = bundle["X_train"]
X_test = bundle["X_test"]
y_test = bundle["y_test"]
feature_names = bundle["feature_names"]
class_names = bundle["class_names"]

st.title("Hybrid LIME-SHAP Explainable AI (XAI) Framework")
st.caption("Interactive Ph.D. Prototype | XGBoost Clinical Classification with Alpha-Weighted Attribution & Stability Diagnostics")

# Sidebar Controls
st.sidebar.header("Control Panel")
instance_idx = st.sidebar.slider("Select Test Sample Index", 0, len(X_test) - 1, 0)
alpha = st.sidebar.slider("Hybrid Weight (Alpha: 1 = Pure SHAP, 0 = Pure LIME)", 0.0, 1.0, 0.5, 0.05)
top_k = st.sidebar.slider("Top-K Features (Fidelity Masking)", 1, 15, 5)
noise_pct = st.sidebar.slider("Gaussian Perturbation Noise (%)", 0.01, 0.10, 0.02, 0.01)

sample = X_test.iloc[instance_idx]
pred_probs = model.predict_proba(pd.DataFrame([sample]))[0]
pred_class = class_names[int(np.argmax(pred_probs))]
actual_class = class_names[int(y_test.iloc[instance_idx])]

# Top Metrics
col1, col2, col3 = st.columns(3)
col1.metric("Predicted Diagnosis", pred_class, f"{max(pred_probs)*100:.2f}% Confidence")
col2.metric("Actual Ground Truth", actual_class)
col3.metric("Hybrid Fusion Weight (α)", f"{alpha:.2f}")

# Compute SHAP
shap_explainer = shap.TreeExplainer(model)
shap_values = shap_explainer.shap_values(X_test.iloc[[instance_idx]])
shap_scores = shap_values[1][0] if isinstance(shap_values, list) else shap_values[0]
shap_df = pd.DataFrame({"Feature": feature_names, "SHAP_Weight": shap_scores})

# Compute LIME
lime_explainer = lime.lime_tabular.LimeTabularExplainer(
    training_data=X_train.values,
    feature_names=feature_names,
    class_names=class_names,
    mode="classification",
    random_state=42
)
lime_exp = lime_explainer.explain_instance(
    data_row=sample.values,
    predict_fn=model.predict_proba,
    num_features=len(feature_names)
)
lime_map = dict(lime_exp.as_list())
lime_weights = []
for feat in feature_names:
    matched = [val for rule, val in lime_map.items() if feat in rule]
    lime_weights.append(matched[0] if matched else 0.0)
lime_df = pd.DataFrame({"Feature": feature_names, "LIME_Weight": lime_weights})

# Merge & Normalize (Cell 4 Logic)
hybrid_df = pd.merge(shap_df, lime_df, on="Feature")
scaler = MinMaxScaler()
hybrid_df["SHAP_Norm"] = scaler.fit_transform(hybrid_df[["SHAP_Weight"]].abs())
hybrid_df["LIME_Norm"] = scaler.fit_transform(hybrid_df[["LIME_Weight"]].abs())
hybrid_df["Hybrid_Score"] = alpha * hybrid_df["SHAP_Norm"] + (1 - alpha) * hybrid_df["LIME_Norm"]

top_features = hybrid_df.sort_values(by="Hybrid_Score", ascending=False).head(10)

# Tabs
tab1, tab2, tab3 = st.tabs(["1. Feature Attribution Comparison", "2. Fidelity & Stability Diagnostics", "3. Sample Feature Values"])

with tab1:
    st.subheader(f"Top 10 Features: SHAP vs LIME vs Hybrid (α = {alpha:.2f})")
    fig, ax = plt.subplots(figsize=(10, 5))
    plot_df = top_features.set_index("Feature")[["SHAP_Norm", "LIME_Norm", "Hybrid_Score"]].iloc[::-1]
    plot_df.plot(kind="barh", ax=ax)
    ax.set_xlabel("Normalized Importance Score (0 to 1)")
    ax.set_title("SHAP vs LIME vs Hybrid Feature Attribution")
    st.pyplot(fig)
    st.dataframe(top_features[["Feature", "SHAP_Weight", "LIME_Weight", "SHAP_Norm", "LIME_Norm", "Hybrid_Score"]], use_container_width=True)

with tab2:
    # Local Fidelity Check (Cell 5 Logic)
    top_k_features = hybrid_df.sort_values(by="Hybrid_Score", ascending=False)["Feature"].head(top_k).tolist()
    orig_prob = pred_probs[1]
    masked_row = sample.copy()
    masked_row[top_k_features] = X_train[top_k_features].mean()
    masked_prob = model.predict_proba(pd.DataFrame([masked_row]))[0][1]
    prob_drop = abs(orig_prob - masked_prob)

    # Stability Check (Gaussian Noise)
    rng = np.random.default_rng(42)
    noisy_sample = sample + rng.normal(0, noise_pct * X_train.std())
    lime_noisy = lime_explainer.explain_instance(
        data_row=noisy_sample.values,
        predict_fn=model.predict_proba,
        num_features=len(feature_names)
    )
    noisy_map = dict(lime_noisy.as_list())
    noisy_lime_weights = [next((v for r, v in noisy_map.items() if f in r), 0.0) for f in feature_names]
    noisy_lime_norm = scaler.fit_transform(np.abs(noisy_lime_weights).reshape(-1, 1)).flatten()
    noisy_hybrid = alpha * hybrid_df["SHAP_Norm"].values + (1 - alpha) * noisy_lime_norm
    rho_hybrid, _ = spearmanr(hybrid_df["Hybrid_Score"].values, noisy_hybrid)

    c1, c2 = st.columns(2)
    c1.metric(f"Local Fidelity Probability Drop (Top-{top_k} Masked)", f"{prob_drop:.4f}")
    c2.metric("Hybrid Perturbation Stability (Spearman ρ)", f"{rho_hybrid:.4f}")
    st.info("Higher probability drop confirms faithful feature selection; higher Spearman ρ (closer to 1.0) confirms rank stability under Gaussian noise.")

with tab3:
    st.subheader("Patient Record Feature Values")
    st.dataframe(sample.to_frame(name="Feature Value"), use_container_width=True)
