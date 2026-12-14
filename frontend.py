import json
import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.environ.get("SALARY_API_URL", "http://127.0.0.1:5000")
QUAL_MAP_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "qual_rank_map.json")


@st.cache_data(ttl=60)
def fetch_metadata():
    try:
        response = requests.get(f"{API_URL}/metadata", timeout=5)
        response.raise_for_status()
        return response.json(), True
    except requests.RequestException:
        with open(QUAL_MAP_PATH, "r", encoding="utf-8") as file:
            qual_map = json.load(file)
        quals = [{"label": k, "rank": int(v)} for k, v in sorted(qual_map.items(), key=lambda item: item[1])]
        return {"qualifications": quals, "clusters": {}}, False


st.set_page_config(page_title="Hyderabad Salary & Cluster Predictor", layout="centered")
st.title("Hyderabad Salaried Employee Predictor")
st.caption("Predicts expected salary (LPA), whether compensation exceeds 15 LPA, and employee career cluster.")

metadata, api_online = fetch_metadata()
if not api_online:
    st.warning("Flask API is not reachable at http://127.0.0.1:5000. Start it with: python app.py")

qual_options = [item["label"] for item in metadata.get("qualifications", [])]
default_qual_index = qual_options.index("BE/ B.Tech (Engineering)") if "BE/ B.Tech (Engineering)" in qual_options else 0

with st.form("prediction_form"):
    company_name = st.text_input("Company Name", placeholder="e.g. TCS, Infosys, Amazon, currently unemployed")
    designation = st.text_input("Designation", placeholder="e.g. Software Developer, Senior Manager")
    qualification = st.selectbox("Highest Qualification", options=qual_options, index=default_qual_index)
    col_exp, col_dual = st.columns(2)
    with col_exp:
        experience_months = st.number_input("Experience (months)", min_value=0, max_value=600, value=60, step=1)
    with col_dual:
        dual_degree_choice = st.selectbox("Dual Degree", options=["No", "Yes"], index=0)
    submitted = st.form_submit_button("Predict Salary & Cluster", use_container_width=True)

if submitted:
    payload = {
        "companyName": company_name.strip() if company_name.strip() else "unknown",
        "designation": designation.strip() if designation.strip() else "unknown",
        "qualificationMas": qualification,
        "has_dual_degree": 1 if dual_degree_choice == "Yes" else 0,
        "experiencemonths": int(experience_months),
    }

    try:
        res = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        res.raise_for_status()
        result = res.json()
    except requests.RequestException as exc:
        st.error(f"Prediction request failed: {exc}")
        st.stop()

    col1, col2, col3 = st.columns(3)
    col1.metric("Predicted Salary", f"{result['predicted_salary_lpa']:.2f} LPA")
    col2.metric("Salary Tier", result["salary_tier"], f"{result['above_15_lpa_probability_pct']:.1f}% chance >15 LPA")
    col3.metric("Predicted Cluster", f"Cluster {result['cluster']}", f"{result['cluster_confidence_pct']:.1f}% confidence")

    profile = result.get("cluster_profile", {})
    if profile:
        st.subheader(f"Cluster {result['cluster']}: {profile.get('title', '')}")
        st.markdown(f"**What this cluster does:** {profile.get('does', '')}")
        st.markdown(f"**What it signifies:** {profile.get('signifies', '')}")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Cluster Avg Salary", f"{profile.get('avg_salary_lpa', 0):.2f} LPA")
        m2.metric("Avg Experience", f"{profile.get('avg_experience_years', 0):.1f} yrs")
        m3.metric("Workforce Share", f"{profile.get('share_pct', 0):.1f}%")
        m4.metric("Dual Degree Rate", f"{profile.get('dual_degree_pct', 0):.1f}%")

        top_desigs = profile.get("top_designations", [])
        if top_desigs:
            desig_text = ", ".join(f"{item['name']} ({item['count']})" for item in top_desigs)
            st.write(f"**Common roles in Cluster {result['cluster']}:** {desig_text}")

    all_clusters = result.get("all_clusters", {})
    if all_clusters:
        with st.expander("Compare Both Workforce Clusters"):
            rows = []
            for key in sorted(all_clusters.keys()):
                item = all_clusters[key]
                rows.append(
                    {
                        "Cluster": f"Cluster {item['cluster']}",
                        "Segment": item["title"],
                        "Employees": item["employee_count"],
                        "Share (%)": item["share_pct"],
                        "Avg Salary (LPA)": item["avg_salary_lpa"],
                        "Salary Range (LPA)": f"{item['min_salary_lpa']} - {item['max_salary_lpa']}",
                        "Avg Exp (Months)": item["avg_experience_months"],
                        "Dual Degree (%)": item["dual_degree_pct"],
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
