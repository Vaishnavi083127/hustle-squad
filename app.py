# drug_app.py

# === Import Libraries ===
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import uvicorn
import threading

import streamlit as st
import requests

# For NLP dummy extraction
from transformers import pipeline

# === NLP Processing ===
# Initialize HuggingFace NER pipeline (this might download models on first run)
ner = pipeline("ner", grouped_entities=True)

def extract_drug_info(text):
    ner_results = ner(text)
    drugs = []
    for ent in ner_results:
        if ent['entity_group'] in ['DRUG', 'CHEMICAL']:
            drugs.append(ent['word'])
    return list(set(drugs))

# === Drug Interaction & Dosage Data ===
drug_interactions = {
    ("Aspirin", "Warfarin"): "High bleeding risk",
    ("Ibuprofen", "Lisinopril"): "Reduced antihypertensive effect",
}

age_dosage = {
    "Aspirin": { "child": "50 mg", "adult": "100 mg", "senior": "75 mg" },
    "Ibuprofen": { "child": "100 mg", "adult": "400 mg", "senior": "200 mg" },
}

alternative_drugs = {
    "Aspirin": ["Acetaminophen"],
    "Warfarin": ["Apixaban"],
}

def detect_interactions(drug_list):
    warnings = []
    for i in range(len(drug_list)):
        for j in range(i+1, len(drug_list)):
            pair = (drug_list[i], drug_list[j])
            rev_pair = (drug_list[j], drug_list[i])
            if pair in drug_interactions:
                warnings.append(f"Interaction between {pair[0]} and {pair[1]}: {drug_interactions[pair]}")
            elif rev_pair in drug_interactions:
                warnings.append(f"Interaction between {rev_pair[0]} and {rev_pair[1]}: {drug_interactions[rev_pair]}")
    return warnings

def recommend_dosage(drug, age):
    if drug not in age_dosage:
        return "No dosage data available"
    if age < 12:
        category = "child"
    elif age >= 65:
        category = "senior"
    else:
        category = "adult"
    return age_dosage[drug].get(category, "No dosage info for age category")

def suggest_alternatives(drug):
    return alternative_drugs.get(drug, [])

# === FastAPI Backend ===
app = FastAPI()

class DrugInfo(BaseModel):
    drugs: List[str]
    age: int
    medical_text: str = ""

@app.post("/analyze/")
def analyze_drugs(data: DrugInfo):
    # Extract drugs if medical_text is provided
    if data.medical_text:
        extracted_drugs = extract_drug_info(data.medical_text)
    else:
        extracted_drugs = data.drugs

    interactions = detect_interactions(extracted_drugs)
    dosages = {drug: recommend_dosage(drug, data.age) for drug in extracted_drugs}
    alternatives = {drug: suggest_alternatives(drug) for drug in extracted_drugs}

    return {
        "extracted_drugs": extracted_drugs,
        "interactions": interactions,
        "dosages": dosages,
        "alternatives": alternatives
    }

# === Streamlit Frontend ===
def run_streamlit():
    st.title("Drug Interaction & Dosage Analyzer")

    age = st.number_input("Patient Age", min_value=0, max_value=120, value=30)

    input_mode = st.radio("Input Mode", ["Enter drugs manually", "Paste medical text"])

    if input_mode == "Enter drugs manually":
        drugs = st.text_input("Enter drugs (comma separated):")
        medical_text = ""
    else:
        medical_text = st.text_area("Paste medical text here:")
        drugs = ""

    if st.button("Analyze"):
        if (input_mode == "Enter drugs manually" and not drugs.strip()) and (input_mode == "Paste medical text" and not medical_text.strip()):
            st.warning("Please enter drugs or medical text!")
        else:
            data = {
                "age": age,
                "drugs": [d.strip() for d in drugs.split(",")] if drugs else [],
                "medical_text": medical_text
            }
            try:
                response = requests.post("http://127.0.0.1:8000/analyze/", json=data)
                if response.status_code == 200:
                    result = response.json()
                    st.subheader("Extracted Drugs")
                    st.write(result["extracted_drugs"])

                    st.subheader("Drug Interactions")
                    if result["interactions"]:
                        for warning in result["interactions"]:
                            st.error(warning)
                    else:
                        st.success("No harmful interactions detected.")

                    st.subheader("Dosage Recommendations")
                    for drug, dose in result["dosages"].items():
                        st.write(f"{drug}: {dose}")

                    st.subheader("Alternative Medication Suggestions")
                    for drug, alts in result["alternatives"].items():
                        if alts:
                            st.write(f"{drug}: {', '.join(alts)}")
                        else:
                            st.write(f"{drug}: No alternatives found.")
                else:
                    st.error("Failed to get response from API.")
            except Exception as e:
                st.error(f"Error connecting to API: {e}")

# === Run FastAPI + Streamlit ===
if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "streamlit":
        # Run streamlit app
        run_streamlit()
    else:
        # Run FastAPI app
        uvicorn.run(app, host="127.0.0.1", port=8000)
