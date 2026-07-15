import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Wholesale Client Segmentation", page_icon="🛒", layout="centered")

# --------------------------------------------------------------------------------
# Load the trained model bundle (pipeline + cluster label map), produced by the
# notebook's "Deployment Preparation" section.
# --------------------------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load("models/wholesale_segmentation_model.joblib")

bundle = load_model()
pipeline = bundle["pipeline"]
label_map = bundle["cluster_label_map"]
feature_names = bundle["feature_names"]

st.title("🛒 Wholesale Client Segmentation")
st.write(
    "Enter a client's **annual spending** (in monetary units) across each product category, "
    "and this app will predict which customer segment they belong to. Predictions are served "
    "by a K-Nearest-Neighbors surrogate trained to reproduce the notebook's DBSCAN clustering."
)

st.subheader("Client Spending")

col1, col2 = st.columns(2)
with col1:
    fresh = st.number_input("Fresh", min_value=0, value=12000, step=100)
    grocery = st.number_input("Grocery", min_value=0, value=7500, step=100)
    detergents_paper = st.number_input("Detergents & Paper", min_value=0, value=2700, step=100)
with col2:
    milk = st.number_input("Milk", min_value=0, value=9600, step=100)
    frozen = st.number_input("Frozen", min_value=0, value=1000, step=100)
    delicassen = st.number_input("Delicassen", min_value=0, value=1300, step=100)

if st.button("Predict Segment", type="primary"):
    input_df = pd.DataFrame(
        [[fresh, milk, grocery, frozen, detergents_paper, delicassen]],
        columns=feature_names,
    )

    prediction = pipeline.predict(input_df)[0]
    segment_name = label_map[prediction]

    if prediction == -1:
        st.warning(f"**Segment:** {segment_name}")
        st.caption(
            "This client's spending pattern doesn't fit neatly into a mainstream group — "
            "it resembles the unusually high-volume / atypical accounts flagged as outliers "
            "during clustering."
        )
    else:
        st.success(f"**Segment:** {segment_name}")

    with st.expander("What you entered"):
        st.dataframe(input_df, use_container_width=True)

st.divider()
st.caption(
    "Model: DBSCAN (eps={:.2f}, min_samples={}), served via a KNN surrogate classifier. "
    "Trained on the UCI/Kaggle Wholesale Customers dataset.".format(
        bundle["dbscan_params"]["eps"], bundle["dbscan_params"]["min_samples"]
    )
)
