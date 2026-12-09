"""JobCheck: screening prototype using the original saved ensemble."""
import streamlit as st
from predict import load_models, predict_ad

st.set_page_config(page_title="JobCheck", page_icon="🔎", layout="centered")

@st.cache_resource
def get_models():
    return load_models()

st.title("JobCheck")
st.write("Screen job advertisements for potential fraud using DistilBERT + LightGBM.")
st.caption("Research prototype. A flag is not proof of fraud; no flag is not a guarantee of legitimacy. Scores are not calibrated probabilities.")
with st.form("ad"):
    title = st.text_input("Job title")
    description = st.text_area("Job description", height=180)
    with st.expander("Additional listing details (optional)"):
        profile = st.text_area("Company profile")
        requirements = st.text_area("Requirements")
        benefits = st.text_area("Benefits")
        experience = st.selectbox("Required experience", ["", "Entry level", "Mid-Senior level", "Associate", "Director", "Executive", "Internship", "Not Applicable"])
        remote = st.checkbox("Remote work listed")
        logo = st.checkbox("Company logo present")
        questions = st.checkbox("Screening questions present")
        st.caption("Unchecked flags are treated as 0 (not present). Missing details may affect the score.")
    submitted = st.form_submit_button("Analyze posting", type="primary")
if submitted:
    if not title.strip() and not description.strip():
        st.warning("Enter a job title or description first.")
    else:
        ad = dict(title=title, description=description, company_profile=profile,
                  requirements=requirements, benefits=benefits, required_experience=experience,
                  telecommuting=int(remote), has_company_logo=int(logo), has_questions=int(questions))
        try:
            with st.spinner("Loading models and analyzing the posting…"):
                result = predict_ad(get_models(), ad)
        except Exception as exc:
            st.error("Unable to load or run the saved models. Check model setup and dependency versions in the README.")
            st.exception(exc)
        else:
            if result["is_fake"]:
                st.warning("Flagged for review")
            else:
                st.success("Not flagged")
            st.metric("Ensemble fraud score", f"{result['ensemble_score']:.4f}")
            left, right = st.columns(2)
            left.metric("DistilBERT score", f"{result['distilbert_score']:.4f}")
            right.metric("LightGBM score", f"{result['lightgbm_score']:.4f}")
            st.caption(f"Review cutoff: {result['threshold']:.4f} · scores at or above the cutoff are flagged. The ensemble combines 20% DistilBERT and 80% LightGBM in log-odds space.")
            st.info("Verify employer identity, contact details and any payment requests independently.")
