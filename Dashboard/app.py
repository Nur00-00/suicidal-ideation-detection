
import os

import numpy as np
import pandas as pd
import streamlit as st
import torch

from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Suicidal Ideation Detection Platform",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.3rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }

    .subtitle {
        font-size: 1.05rem;
        color: #6b7280;
        margin-bottom: 1.5rem;
    }

    .result-card {
        padding: 1.2rem;
        border-radius: 12px;
        border: 1px solid #d1d5db;
        background-color: #f9fafb;
        margin-top: 1rem;
    }

    .risk-card {
        padding: 1.2rem;
        border-radius: 12px;
        border: 1px solid #ef4444;
        background-color: #fef2f2;
        margin-top: 1rem;
    }

    .safe-card {
        padding: 1.2rem;
        border-radius: 12px;
        border: 1px solid #10b981;
        background-color: #ecfdf5;
        margin-top: 1rem;
    }

    .small-note {
        font-size: 0.88rem;
        color: #6b7280;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# CONSTANTS
# ============================================================

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 256

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

PROJECT_DIR = os.path.dirname(BASE_DIR)

MODEL_PATH = os.path.join(
    PROJECT_DIR,
    "Models",
    "DistilBERT_Model.pth"
)

METRICS_PATH = os.path.join(
    PROJECT_DIR,
    "Results",
    "Model_Comparison_Percentage.csv"
)

DISTILBERT_METRICS_PATH = os.path.join(
    PROJECT_DIR,
    "Results",
    "DistilBERT_Metrics.csv"
)

BILSTM_METRICS_PATH = os.path.join(
    PROJECT_DIR,
    "Results",
    "BiLSTM_Metrics.csv"
)

HYBRID_METRICS_PATH = os.path.join(
    PROJECT_DIR,
    "Results",
    "Hybrid_Metrics.csv"
)

LABEL_MAPPING = {
    0: "Non-Suicidal",
    1: "Suicidal"
}


# ============================================================
# FILE VALIDATION
# ============================================================

if not os.path.exists(MODEL_PATH):
    st.error(
        f"Model file was not found at: {MODEL_PATH}"
    )
    st.stop()
