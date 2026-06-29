import time
from typing import Dict, TypedDict, Literal
import pandas as pd
import os
from agent.tools import bayesian_cross_check, check_reference_ranges, mcp_guideline_search_mock

# State Definition
class AgentState(TypedDict):
    csv_file_path: str
    patient_id: str
    patient_meta: Dict
    extracted_metrics: Dict
    is_anomalous: bool
    anomalies: Dict[str, str]
    primary_insights: str
    guideline_validation: str
    statistical_probs: Dict
    final_report: str
    human_approved: bool

# Nodes Implementation


def _safe_gemini_invoke(prompt: str, api_key: str) -> str:
    """
    Gemini primary inference with retry + fallback.
    Handles:
    - 503 UNAVAILABLE / high demand: retry then fallback
    - 429 RESOURCE_EXHAUSTED / quota: fallback immediately
    - 404 NOT_FOUND: fallback immediately
    """
    from langchain_google_genai import ChatGoogleGenerativeAI

    model_candidates = []
    for name in [
        os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite"),
        os.getenv("GEMINI_FALLBACK_MODEL", "gemini-2.5-flash"),
        os.getenv("GEMINI_FALLBACK_MODEL_2", "gemini-3.5-flash"),
    ]:
        if name and name not in model_candidates:
            model_candidates.append(name)

    last_error = None

    for model_name in model_candidates:
        for attempt in range(3):
            try:
                llm = ChatGoogleGenerativeAI(
                    model=model_name,
                    google_api_key=api_key,
                    temperature=0.2,
                )
                response = llm.invoke(prompt)
                return response.content

            except Exception as e:
                last_error = e
                msg = str(e)

                # 429: quota/rate limit. Do not keep burning retries on the same model.
                # Move to the next model candidate.
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg or "quota" in msg.lower():
                    break

                # 404: model name unavailable. Move to the next model candidate.
                if "404" in msg or "NOT_FOUND" in msg:
                    break

                # 503: temporary high demand. Retry a little, then fallback.
                if "503" in msg or "UNAVAILABLE" in msg or "high demand" in msg:
                    time.sleep(min(2 ** attempt, 8))
                    continue

                return f"LLM Error: {e}"

    return (
        "[LLM unavailable: Gemini quota/rate limit or temporary service issue. "
        "Showing guideline and statistical checks as fallback.] "
        f"Last error: {last_error}"
    )


def data_extractor_node(state: AgentState) -> Dict:
    print("[Agent] Data Extractor: Parsing CSV and masking PII...")
    df = pd.read_csv(state["csv_file_path"])
    # Find patient by ID
    patient_row = df[df["PatientID"] == state["patient_id"]]
    if patient_row.empty:
        raise ValueError(f"Patient ID {state['patient_id']} not found in CSV.")
        
    patient_data = patient_row.iloc[0].to_dict()
    
    # Mask PII (OwnerName, OwnerPhone)
    patient_meta = {
        "age": patient_data.get("Age"),
        "breed": patient_data.get("Breed"),
        "species": patient_data.get("Species", "Dog"),
        "pii_masked": True
    }
    
    expected_metrics = ["ALT", "AST", "ALP", "GGT", "TBIL", "BUN", "CREA", "PHOS", "CA", "TP", "ALB", "GLU", "LIP", "WBC", "RBC", "HCT", "PLT"]
    metrics = {}
    for m in expected_metrics:
        if m in patient_data and pd.notna(patient_data[m]):
            metrics[m] = float(patient_data[m])
    
    return {
        "patient_meta": patient_meta,
        "extracted_metrics": metrics
    }

def anomaly_screener_node(state: AgentState) -> Dict:
    print("[Agent] Anomaly Screener: Checking against reference ranges...")
    metrics = state["extracted_metrics"]
    species = state["patient_meta"].get("species", "Dog")
    
    is_anomalous, anomalies = check_reference_ranges(metrics, species)
    return {"is_anomalous": is_anomalous, "anomalies": anomalies}

def get_google_api_key():
    """Attempt to securely load GOOGLE_API_KEY from Kaggle Secrets, falling back to local env."""
    try:
        from kaggle_secrets import UserSecretsClient
        user_secrets = UserSecretsClient()
        return user_secrets.get_secret("GOOGLE_API_KEY")
    except ImportError:
        pass # Not in Kaggle environment
    except Exception as e:
        print(f"Error fetching Kaggle secret: {e}")
        
    # Fallback to local environment variable
    return os.environ.get("GOOGLE_API_KEY", "")

def primary_predictor_node(state: AgentState) -> Dict:
    print("[Agent] Primary Predictor: Inferring possible conditions using LLM...")
    anomalies = state.get("anomalies", {})
    if not anomalies:
        return {"primary_insights": "No anomalies detected. Patient appears healthy."}
        
    api_key = get_google_api_key()
    
    if not api_key:
        # PoC Fallback mode if API key is not provided
        insights = []
        if "ALP" in anomalies and "High" in anomalies["ALP"]:
            insights.append("High ALP suggests possible hepatobiliary disease or Cushing's.")
        if "ALT" in anomalies and "High" in anomalies["ALT"]:
            insights.append("High ALT indicates potential hepatocellular injury.")
        if "BUN" in anomalies and "High" in anomalies["BUN"]:
            insights.append("High BUN suggests possible renal insufficiency or dehydration.")
            
        insight_text = "[PoC Mode - API Key not found] " + " ".join(insights)
        if state["patient_meta"].get("age", 0) > 10:
            insight_text += " Given the senior age, age-related chronic conditions should also be considered."
        return {"primary_insights": insight_text}
        
    try:
        prompt = f"""
        You are an expert veterinary AI. Based on the following blood test anomalies and patient information,
        infer the possible diseases and explain your reasoning concisely in English.
        Patient Info: {state.get('patient_meta')}
        Anomalies: {anomalies}
        """
        response_content = _safe_gemini_invoke(prompt, api_key)
        return {"primary_insights": response_content}
    except Exception as e:
        error_msg = str(e)
        # truncate massive raw error dumps (like 'extras': {'signature': ...})
        if "extras" in error_msg:
            error_msg = error_msg.split("extras")[0] + "..."
        return {"primary_insights": f"LLM Error: {error_msg}"}

def translator_node(state: AgentState) -> Dict:
    print("[Agent] Translator: Translating primary insights into Japanese...")
    insights = state.get("primary_insights", "")
    
    if "LLM Error" in insights or "[PoC Mode" in insights:
        return {"primary_insights": insights + "\n\n---\n\n【日本語訳】\n" + insights}
        
    api_key = get_google_api_key()
    if not api_key:
        return {"primary_insights": insights}
        
    try:
        prompt = f"""
        Translate the following veterinary medical text into professional Japanese.
        Keep the medical terms accurate.
        
        Text to translate:
        {insights}
        """
        ja_translation = _safe_gemini_invoke(prompt, api_key)
        combined_insights = f"{insights}\n\n---\n\n【日本語訳】\n{ja_translation}"
        return {"primary_insights": combined_insights}
    except Exception as e:
        error_msg = str(e)
        if "extras" in error_msg:
            error_msg = error_msg.split("extras")[0] + "..."
        return {"primary_insights": insights + f"\n\n---\n\n[Translation Error: {error_msg}]"}

def guideline_validator_node(state: AgentState) -> Dict:
    print("[Agent] Guideline Validator: Searching standard guidelines...")
    anomalies = state["anomalies"]
    queries = list(anomalies.keys())
    
    validation_texts = []
    for query in queries:
        guideline_query = {query: anomalies.get(query)} if isinstance(anomalies, dict) and query in anomalies else query
        guideline = mcp_guideline_search_mock(guideline_query)
        validation_texts.append(f"[{query}] {guideline}")
        
    return {"guideline_validation": "\n".join(validation_texts)}

def cross_checker_node(state: AgentState) -> Dict:
    print("[Agent] Cross Checker: Running Bayesian inference model...")
    metrics = state["extracted_metrics"]
    meta = state["patient_meta"]
    
    probs = bayesian_cross_check(metrics, meta)
    return {"statistical_probs": probs}

def report_generator_node(state: AgentState) -> Dict:
    print("[Agent] Report Generator: Compiling final report...")
    
    if not state.get("is_anomalous", False):
        report = (
            "=========================================\n"
            "        CLINICAL REPORT (NORMAL)         \n"
            "=========================================\n"
            "All tested metrics are within normal species reference ranges.\n"
            "No further diagnostic steps are strictly necessary at this time."
        )
        return {"final_report": report}

    insights = state.get("primary_insights", "")
    validation = state.get("guideline_validation", "")
    probs = state.get("statistical_probs", {})
    
    report = (
        "=========================================\n"
        "        CLINICAL SUPPORT REPORT          \n"
        "=========================================\n"
        f"【Primary Inference】\n{insights}\n\n"
        f"【Guideline Validation (MCP Mock)】\n{validation}\n\n"
        f"【Statistical Cross-Check (Bayesian)】\n"
        f"  - Gallbladder Mucocele Prob: {probs.get('Gallbladder_Mucocele_Prob', 0) * 100}%\n"
        f"  - Methodology: {probs.get('Methodology', 'N/A')}\n\n"
        "【Recommendations】\n"
        "- Consider imaging (Ultrasound) based on guidelines.\n"
        "========================================="
    )
    return {"final_report": report}
