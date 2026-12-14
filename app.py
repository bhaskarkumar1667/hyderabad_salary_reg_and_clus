from collections import Counter
import csv
import json
import os
import pickle
import re
import statistics

from flask import Flask, jsonify, request, send_from_directory
import numpy as np
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
CLEANED_DATASET_PATH = os.path.join(BASE_DIR, "datasets", "hyderabad-salaried-employees-cleaned.csv")
CLUSTERED_DATASET_PATH = os.path.join(BASE_DIR, "datasets", "hyderabad-salaried-employees-clustered.csv")

NUM_COLS = [
    "qualificationMas",
    "experiencemonths",
    "exp_years",
    "exp_log",
    "qual_x_exp",
    "has_dual_degree",
    "is_senior",
    "is_manager",
    "is_tech",
    "is_unemployed",
    "is_unknown_desig",
    "desig_word_count",
    "comp_freq",
    "desig_freq",
]
CAT_COLS = ["companyName", "designation"]

SENIOR_PATTERN = re.compile(r"\b(?:sr|senior|lead|principal|staff|specialist|consultant)\b")
MANAGER_PATTERN = re.compile(r"\b(?:manager|mgr|head|director|vp|avp|gm|chief|president|lead)\b")
TECH_PATTERN = re.compile(r"\b(?:software|developer|engineer|architect|analyst|data|devops|qa|test|sap|java|python|cloud|system|network|database)\b")

CLUSTER_MEANINGS = {
    0: {
        "title": "Early-to-Mid Career / Core Compensation Segment",
        "does": "Groups mainstream individual contributors, software developers, analysts, and first-line or assistant managers in the first half of their careers.",
        "signifies": "Represents the core Hyderabad workforce (~78% of employees) with moderate experience and entry-to-mid pay bands where compensation grows steadily with skills, company scale, and tenure.",
    },
    1: {
        "title": "Senior / Veteran Leadership & High-Compensation Segment",
        "does": "Groups long-tenured specialists, project managers, senior managers, and leadership roles with substantially higher experience and dual-degree representation.",
        "signifies": "Represents the upper experience and compensation tier (~22% of employees) where career longevity and leadership designations push salaries significantly higher, frequently crossing 15 LPA.",
    },
}


def load_pickle(filename):
    with open(os.path.join(MODELS_DIR, filename), "rb") as file:
        return pickle.load(file)


def load_json(filename):
    with open(os.path.join(MODELS_DIR, filename), "r", encoding="utf-8") as file:
        return json.load(file)


def load_frequency_maps():
    with open(CLEANED_DATASET_PATH, "r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    train_idx, _ = train_test_split(list(range(len(rows))), test_size=0.2, random_state=42)
    comp_freq = Counter(rows[i]["companyName"] for i in train_idx)
    desig_freq = Counter(rows[i]["designation"] for i in train_idx)
    return dict(comp_freq), dict(desig_freq)


def build_cluster_profiles():
    grouped = {}
    total_rows = 0
    with open(CLUSTERED_DATASET_PATH, "r", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            total_rows += 1
            cid = int(float(row["cluster"]))
            bucket = grouped.setdefault(
                cid,
                {"salaries": [], "exps": [], "quals": [], "duals": [], "desigs": Counter()},
            )
            bucket["salaries"].append(float(row["salary"]))
            bucket["exps"].append(float(row["experiencemonths"]))
            bucket["quals"].append(float(row["qualificationMas"]))
            bucket["duals"].append(int(float(row["has_dual_degree"])))
            desig = row["designation"]
            if desig != "unknown":
                bucket["desigs"][desig] += 1

    profiles = {}
    for cid in sorted(grouped.keys()):
        bucket = grouped[cid]
        count = len(bucket["salaries"])
        meta = CLUSTER_MEANINGS.get(cid, {"title": f"Cluster {cid}", "does": "", "signifies": ""})
        avg_exp = sum(bucket["exps"]) / count
        profiles[str(cid)] = {
            "cluster": cid,
            "title": meta["title"],
            "does": meta["does"],
            "signifies": meta["signifies"],
            "employee_count": count,
            "share_pct": round((count / total_rows) * 100, 2),
            "avg_salary_lpa": round(sum(bucket["salaries"]) / count, 2),
            "median_salary_lpa": round(statistics.median(bucket["salaries"]), 2),
            "min_salary_lpa": round(min(bucket["salaries"]), 2),
            "max_salary_lpa": round(max(bucket["salaries"]), 2),
            "avg_experience_months": round(avg_exp, 2),
            "avg_experience_years": round(avg_exp / 12.0, 2),
            "min_experience_months": round(min(bucket["exps"]), 2),
            "max_experience_months": round(max(bucket["exps"]), 2),
            "avg_qualification_rank": round(sum(bucket["quals"]) / count, 2),
            "dual_degree_pct": round((sum(bucket["duals"]) / count) * 100, 2),
            "top_designations": [
                {"name": str(k), "count": int(v)} for k, v in bucket["desigs"].most_common(5)
            ],
        }
    return profiles


def clean_text(value):
    if value is None:
        return "unknown"
    text = str(value).strip().lower()
    return text if text else "unknown"


def resolve_qualification_rank(raw_qual, qual_rank_map):
    if isinstance(raw_qual, (int, float)) and not isinstance(raw_qual, bool):
        return int(raw_qual)
    qual_text = str(raw_qual or "").strip()
    if qual_text in qual_rank_map:
        return int(qual_rank_map[qual_text])
    return int(qual_rank_map.get("Unknown", 11))


def build_feature_matrix(payload, artifacts):
    company_name = clean_text(payload.get("companyName"))
    designation = clean_text(payload.get("designation"))
    qual_rank = resolve_qualification_rank(payload.get("qualificationMas"), artifacts["qual_rank_map"])
    has_dual_degree = 1 if payload.get("has_dual_degree") in (1, True, "1", "true", "True", "yes", "Yes") else 0
    exp_months = max(0.0, float(payload.get("experiencemonths", 0)))

    num_row = {
        "qualificationMas": qual_rank,
        "experiencemonths": exp_months,
        "exp_years": exp_months / 12.0,
        "exp_log": float(np.log1p(exp_months)),
        "qual_x_exp": qual_rank * exp_months,
        "has_dual_degree": has_dual_degree,
        "is_senior": 1 if SENIOR_PATTERN.search(designation) else 0,
        "is_manager": 1 if MANAGER_PATTERN.search(designation) else 0,
        "is_tech": 1 if TECH_PATTERN.search(designation) else 0,
        "is_unemployed": 1 if company_name == "currently unemployed" else 0,
        "is_unknown_desig": 1 if designation == "unknown" else 0,
        "desig_word_count": len(designation.split()),
        "comp_freq": int(artifacts["comp_freq"].get(company_name, 1)),
        "desig_freq": int(artifacts["desig_freq"].get(designation, 1)),
    }

    num_values = [[float(num_row[col]) for col in NUM_COLS]]
    cat_values = [[company_name, designation]]

    x_num = artifacts["standard_scaler"].transform(np.asarray(num_values, dtype=float))
    x_cat = artifacts["ordinal_encoder"].transform(np.asarray(cat_values, dtype=object))
    return np.hstack([x_num, x_cat])


def load_artifacts():
    comp_freq, desig_freq = load_frequency_maps()
    return {
        "qual_rank_map": load_json("qual_rank_map.json"),
        "standard_scaler": load_pickle("standard_scaler.pkl"),
        "ordinal_encoder": load_pickle("ordinal_encoder.pkl"),
        "salary_model": load_pickle("best_salary_model.pkl"),
        "tier_model": load_pickle("best_salary_tier_classifier.pkl"),
        "cluster_model": load_pickle("best_cluster_classifier.pkl"),
        "comp_freq": comp_freq,
        "desig_freq": desig_freq,
        "cluster_profiles": build_cluster_profiles(),
    }


app = Flask(__name__)
ARTIFACTS = load_artifacts()


@app.route("/", methods=["GET"])
def home():
    return send_from_directory(os.path.join(BASE_DIR, "public"), "index.html")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/metadata", methods=["GET"])
def metadata():
    sorted_quals = [
        {"label": label, "rank": int(rank)}
        for label, rank in sorted(ARTIFACTS["qual_rank_map"].items(), key=lambda item: item[1])
    ]
    return jsonify(
        {
            "qualifications": sorted_quals,
            "clusters": ARTIFACTS["cluster_profiles"],
        }
    )


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    required_fields = ["companyName", "designation", "qualificationMas", "has_dual_degree", "experiencemonths"]
    missing = [field for field in required_fields if field not in payload]
    if missing:
        return jsonify({"error": f"Missing required fields: {', '.join(missing)}"}), 400

    try:
        float(payload["experiencemonths"])
    except (TypeError, ValueError):
        return jsonify({"error": "experiencemonths must be a valid number"}), 400

    features = build_feature_matrix(payload, ARTIFACTS)

    raw_log_pred = float(ARTIFACTS["salary_model"].predict(features)[0])
    predicted_salary = max(0.0, float(np.expm1(raw_log_pred)))

    tier_pred = int(ARTIFACTS["tier_model"].predict(features)[0])
    tier_probs = ARTIFACTS["tier_model"].predict_proba(features)[0]
    high_salary_prob = float(tier_probs[1]) if len(tier_probs) > 1 else float(tier_pred)

    cluster_pred = int(ARTIFACTS["cluster_model"].predict(features)[0])
    cluster_probs = ARTIFACTS["cluster_model"].predict_proba(features)[0]
    cluster_classes = [int(c) for c in ARTIFACTS["cluster_model"].classes_]
    cluster_prob = float(cluster_probs[cluster_classes.index(cluster_pred)])

    return jsonify(
        {
            "predicted_salary_lpa": round(predicted_salary, 2),
            "salary_tier": "> 15 LPA" if tier_pred == 1 else "<= 15 LPA",
            "salary_tier_code": tier_pred,
            "above_15_lpa_probability_pct": round(high_salary_prob * 100, 2),
            "cluster": cluster_pred,
            "cluster_confidence_pct": round(cluster_prob * 100, 2),
            "cluster_profile": ARTIFACTS["cluster_profiles"].get(str(cluster_pred), {}),
            "all_clusters": ARTIFACTS["cluster_profiles"],
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
