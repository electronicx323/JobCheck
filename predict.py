"""
Ready-made prediction function for the Streamlit app.

Usage (inside the Streamlit app):
    from predict import load_models, predict_ad
    models = load_models()          # wrap in @st.cache_resource
    result = predict_ad(models, ad) # ad = dict with the job ad fields

Needs: pip install torch transformers scikit-learn==<same as Colab> lightgbm joblib pandas numpy scipy
The .joblib files were saved in Colab, so use the same scikit-learn / lightgbm
versions as Colab had (check with `pip show scikit-learn lightgbm` in Colab).
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from fetch_model import ensure_model_weights

HERE = os.path.dirname(os.path.abspath(__file__))
BERT_DIR = os.path.join(HERE, "distilbert")
LGBM_DIR = os.path.join(HERE, "lightgbm_ensemble")

# All fields the models can use. Missing ones may be left as "".
FIELDS = ["title", "company_profile", "description", "requirements", "benefits",
          "location", "department", "salary_range", "employment_type",
          "required_experience", "required_education", "industry", "function",
          "telecommuting", "has_company_logo", "has_questions"]


def load_models():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    ensure_model_weights()
    tokenizer = AutoTokenizer.from_pretrained(BERT_DIR)
    bert = AutoModelForSequenceClassification.from_pretrained(BERT_DIR).eval()
    pipe = joblib.load(os.path.join(LGBM_DIR, "feature_pipeline.joblib"))
    lgbm = joblib.load(os.path.join(LGBM_DIR, "lightgbm.joblib"))
    with open(os.path.join(LGBM_DIR, "config.json")) as f:
        cfg = json.load(f)
    return {"tokenizer": tokenizer, "bert": bert, "pipe": pipe, "lgbm": lgbm, "cfg": cfg}


def _bert_score(m, ad):
    # Same input as in training: title + " " + description, whitespace squashed, lower case, 256 tokens
    text = " ".join(f"{ad.get('title', '')} {ad.get('description', '')}".split()).lower()
    enc = m["tokenizer"](text, truncation=True, max_length=256, return_tensors="pt")
    with torch.no_grad():
        logit = m["bert"](**enc).logits.squeeze().item()
    return 1 / (1 + np.exp(-logit))


def _lgbm_score(m, ad):
    pipe = m["pipe"]
    row = {k: ad.get(k, 0 if k in pipe["bin_cols"] else "") for k in FIELDS}
    for k in pipe["bin_cols"]:
        if row[k] is None or row[k] == "" or pd.isna(row[k]):
            row[k] = 0
    f = pd.DataFrame([row])
    # same preparation as prepare() in the v2/v3 notebook
    for c in pipe["text_cols"]:
        f[c + "_txt"] = f[c].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip().str.lower()
    f["country"] = f["location"].fillna("").astype(str).str.split(",").str[0]
    for c in pipe["cat_cols"]:
        f[c] = f[c].fillna("").astype(str).str.strip().str.lower().replace("", "missing")

    parts = []
    for g in pipe["selected_groups"]:
        t = pipe["transformers"].get(g)
        if g.startswith("text_"):
            parts.append(t.transform(f[g[5:] + "_txt"]))
        elif g.startswith("cat_"):
            parts.append(t.transform(f[[g[4:]]]))
        elif g == "binary_flags":
            parts.append(sparse.csr_matrix(f[pipe["bin_cols"]].astype(np.float32).to_numpy()))
        else:
            raise ValueError(f"Group {g} not handled - see notebook v2 for missing_fields/engineered")
    X = sparse.hstack(parts).tocsr()
    return float(m["lgbm"].predict_proba(X)[:, 1][0])


def predict_ad(m, ad):
    cfg = m["cfg"]
    p_bert = _bert_score(m, ad)
    p_lgbm = _lgbm_score(m, ad)
    logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    w = cfg["distilbert_weight"]
    p_ens = 1 / (1 + np.exp(-(w * logit(p_bert) + (1 - w) * logit(p_lgbm))))
    return {
        "distilbert_score": p_bert,
        "lightgbm_score": p_lgbm,
        "ensemble_score": float(p_ens),
        "is_fake": bool(p_ens >= cfg["ensemble_threshold"]),
        "threshold": cfg["ensemble_threshold"],
    }


if __name__ == "__main__":
    m = load_models()
    demo = {"title": "Data Entry Clerk - work from home", "description": "Earn $5000 weekly, no experience needed! Send your bank details.",
            "telecommuting": 1, "has_company_logo": 0, "has_questions": 0}
    print(predict_ad(m, demo))
