import streamlit as st
import pandas as pd
import joblib

# ----------------------------------
# AquaSense AI - Water Quality System
# ----------------------------------

st.set_page_config(
    page_title="AquaSense AI",
    page_icon="💧",
    layout="wide"
)
# ----------------------------------
# AquaSense AI - Custom CSS Styling
# ----------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #f0f7fa;
}

.main .block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1200px;
}

h1 {
    color: #075985;
    font-weight: 800;
}

h2, h3 {
    color: #0f766e;
}

.stForm {
    background-color: white;
    padding: 25px;
    border-radius: 15px;
    border: 1px solid #dbeafe;
}

.stButton > button,
.stFormSubmitButton > button {
    background-color: #0f766e;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 12px;
    font-weight: bold;
    width: 100%;
    min-height: 48px;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: #115e59;
    color: white;
}

div[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #dbeafe;
    padding: 20px;
    border-radius: 12px;
}

/* Mobile Responsive Layout */

@media screen and (max-width: 768px) {

    .main .block-container {
        padding-left: 1rem !important;
        padding-right: 1rem !important;
        padding-top: 1rem !important;
    }

    /* Stack columns on smaller screens */
    div[data-testid="stHorizontalBlock"] {
        flex-wrap: wrap !important;
    }

    div[data-testid="column"] {
        flex: 1 1 100% !important;
        width: 100% !important;
        min-width: 100% !important;
    }

    /* Reduce form spacing */
    .stForm {
        padding: 15px !important;
    }

    /* Make dashboard header fit mobile */
    div[style*="linear-gradient(120deg"] {
        padding: 20px !important;
        border-radius: 12px !important;
    }

    div[style*="linear-gradient(120deg"] h1 {
        font-size: 28px !important;
        line-height: 1.3 !important;
    }

    div[style*="linear-gradient(120deg"] h3 {
        font-size: 18px !important;
        line-height: 1.4 !important;
    }

    div[style*="linear-gradient(120deg"] p {
        font-size: 14px !important;
        line-height: 1.5 !important;
    }

    /* Smaller result metric cards */
    div[data-testid="stMetric"] {
        padding: 15px !important;
    }

    /* Keep content within phone screen */
    .stMarkdown,
    .stAlert {
        overflow-wrap: break-word;
    }

}

</style>
""", unsafe_allow_html=True)


# Load trained machine learning model
@st.cache_resource
def load_model():
    model = joblib.load("aquasense_final_model (1).pkl")
    feature_names = joblib.load("aquasense_feature_names.pkl")
    return model, feature_names


try:
    model, feature_names = load_model()
except Exception as e:
    st.error(f"Unable to load the machine learning model: {e}")
    st.stop()


# ----------------------------------
# Professional AquaSense AI Header
# ----------------------------------

st.markdown("""
<div style="background:linear-gradient(120deg,#075985,#0f766e);padding:35px;border-radius:18px;margin-bottom:25px;color:white;">
<h1 style="color:white;font-size:38px;">💧 AquaSense AI</h1>
<h3 style="color:#e0f2fe;font-weight:500;">Intelligent Water Quality Monitoring and Prediction System</h3>
<p style="color:white;font-size:16px;">Machine Learning-based water potability prediction using nine water quality parameters.</p>
<span style="background-color:rgba(255,255,255,0.2);padding:7px 15px;border-radius:20px;font-size:13px;">Research Prototype | ML Prediction System</span>
</div>
""", unsafe_allow_html=True)

st.write(
    "Enter the water quality parameters below. "
    "The trained Machine Learning model will predict whether "
    "the water sample is potable or non-potable."
)

st.info(
    "This is a research prototype using manual parameter inputs. "
    "Physical IoT sensors are not currently connected."
)


# Input form
st.header("Water Quality Parameters")

with st.form("water_quality_form"):

    col1, col2, col3 = st.columns(3)

    with col1:
        ph = st.number_input(
            "pH",
            min_value=0.0,
            max_value=14.0,
            value=7.0,
            step=0.1
        )

        hardness = st.number_input(
            "Hardness",
            min_value=0.0,
            value=200.0,
            step=1.0
        )

        solids = st.number_input(
            "Solids",
            min_value=0.0,
            value=15000.0,
            step=100.0
        )

    with col2:
        chloramines = st.number_input(
            "Chloramines",
            min_value=0.0,
            value=7.0,
            step=0.1
        )

        sulfate = st.number_input(
            "Sulfate",
            min_value=0.0,
            value=300.0,
            step=1.0
        )

        conductivity = st.number_input(
            "Conductivity",
            min_value=0.0,
            value=400.0,
            step=1.0
        )

    with col3:
        organic_carbon = st.number_input(
            "Organic Carbon",
            min_value=0.0,
            value=10.0,
            step=0.1
        )

        trihalomethanes = st.number_input(
            "Trihalomethanes",
            min_value=0.0,
            value=70.0,
            step=0.1
        )

        turbidity = st.number_input(
            "Turbidity",
            min_value=0.0,
            value=4.0,
            step=0.1
        )

    predict_button = st.form_submit_button(
        "🔍 Predict Water Quality",
        use_container_width=True
    )


# Prediction section
if predict_button:

    input_values = {
        "ph": ph,
        "Hardness": hardness,
        "Solids": solids,
        "Chloramines": chloramines,
        "Sulfate": sulfate,
        "Conductivity": conductivity,
        "Organic_carbon": organic_carbon,
        "Trihalomethanes": trihalomethanes,
        "Turbidity": turbidity
    }

    input_data = pd.DataFrame(
        [input_values],
        columns=feature_names
    )

    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]

    class_index = list(model.classes_).index(prediction)
    prediction_probability = probabilities[class_index] * 100

        # ----------------------------------
    # Professional Prediction Dashboard
    # ----------------------------------

    st.markdown("""
    <h2 style="color:#075985;">📊 Water Quality Prediction Results</h2>
    <p style="color:#64748b;">
    Machine Learning-based analysis of the submitted water quality parameters.
    </p>
    """, unsafe_allow_html=True)

    if int(prediction) == 1:

        st.markdown("""
        <div style="
            background:linear-gradient(120deg,#dcfce7,#bbf7d0);
            padding:25px;
            border-radius:15px;
            border-left:6px solid #16a34a;
            margin-bottom:20px;">
            <h2 style="color:#166534;">💧 POTABLE</h2>
            <p style="color:#166534;font-size:17px;">
            The model predicts that this water sample is potable.
            </p>
        </div>
        """, unsafe_allow_html=True)

    else:

        st.markdown("""
        <div style="
            background:linear-gradient(120deg,#fee2e2,#fecaca);
            padding:25px;
            border-radius:15px;
            border-left:6px solid #dc2626;
            margin-bottom:20px;">
            <h2 style="color:#991b1b;">⚠️ NON-POTABLE</h2>
            <p style="color:#991b1b;font-size:17px;">
            The model predicts that this water sample is non-potable.
            </p>
        </div>
        """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Potable Probability",
            f"{probabilities[list(model.classes_).index(1)] * 100:.2f}%"
        )

    with col2:
        st.metric(
            "Non-potable Probability",
            f"{probabilities[list(model.classes_).index(0)] * 100:.2f}%"
        )

    st.subheader("Model Probability Comparison")

    probability_chart = pd.DataFrame({
        "Water Quality Class": ["Potable", "Non-potable"],
        "Probability (%)": [
            probabilities[list(model.classes_).index(1)] * 100,
            probabilities[list(model.classes_).index(0)] * 100
        ]
    })

    col1, col2, col3 = st.columns([1, 1.5, 1])

    with col2:
     st.bar_chart(
        probability_chart,
        x="Water Quality Class",
        y="Probability (%)", 
        height=300
    )

    st.info(
        "The result is an ML model prediction, not a laboratory-confirmed "
        "drinking water safety assessment. The model's probabilities are "
        "estimates and should not be treated as guarantees."
    )


    # Footer
    st.divider()

    st.caption(
        "AquaSense AI | Final Year IT Research Project | "
        "Machine Learning-Based Water Quality Prediction"
    )