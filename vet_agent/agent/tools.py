from typing import Dict

def bayesian_cross_check(metrics: Dict[str, float], patient_info: Dict) -> Dict[str, any]:
    """
    Calculates disease probability using Bayesian inference.
    Example: Gallbladder Mucocele (GBM) in senior dogs based on ALP/GGT.
    """
    age = patient_info.get("age", 0)
    species = patient_info.get("species", "Dog")
    
    if species != "Dog":
        return {
            "Gallbladder_Mucocele_Prob": 0.0,
            "Methodology": "N/A - Model tailored for Dogs",
            "Message": "Bayesian model for this species is not available."
        }

    # Prior probability P(GBM)
    prior_gbm = 0.05 
    if age >= 10:
        prior_gbm = 0.15  # Higher prior for seniors
        
    alp = metrics.get("ALP", 0)
    ggt = metrics.get("GGT", 0)
    
    if alp > 500 and ggt > 20:
        likelihood_ratio = 4.5
    elif alp > 300:
        likelihood_ratio = 2.0
    else:
        likelihood_ratio = 0.5
        
    # Bayesian update using Odds
    prior_odds = prior_gbm / (1 - prior_gbm)
    posterior_odds = prior_odds * likelihood_ratio
    posterior_gbm = posterior_odds / (1 + posterior_odds)
    
    return {
        "Gallbladder_Mucocele_Prob": round(posterior_gbm, 3),
        "Methodology": "Naive Bayesian Updating based on ALP/GGT Likelihood"
    }

def mcp_guideline_search_mock(query):
    """
    Mock guideline search.

    query can be:
    - "ALT"
    - {"ALT": "High (500.0 > 100)"}
    - {"ALT": "Low (3.0 < 10)"}
    """

    if isinstance(query, dict):
        query_text = " ".join(f"{k}: {v}" for k, v in query.items())
    else:
        query_text = str(query)

    query_upper = query_text.upper()

    def is_high():
        return "HIGH" in query_upper or "高" in query_text or ">" in query_text

    def is_low():
        return "LOW" in query_upper or "低" in query_text or "<" in query_text or "BELOW" in query_upper

    if "ALT" in query_upper:
        if is_low():
            return (
                "[ALT] ALT is below reference range. Low ALT is usually less specific than high ALT; "
                "interpret with clinical context, nutrition status, liver size/function, and other chemistry values."
            )
        if is_high():
            return (
                "[ALT] ALT > 2x upper limit indicates possible hepatocellular injury. "
                "Consider bile acids test, bilirubin, ALP/GGT, medication history, and ultrasound."
            )
        return "[ALT] ALT abnormality detected. Interpret with the measured value and reference range."

    if "AST" in query_upper:
        if is_low():
            return (
                "[AST] AST is below reference range. Low AST is usually less clinically specific; "
                "interpret with overall chemistry panel and clinical context."
            )
        if is_high():
            return (
                "[AST] AST elevation may reflect hepatocellular injury or muscle injury. "
                "Interpret with ALT, CK, hemolysis status, and clinical signs."
            )
        return "[AST] AST abnormality detected. Interpret with the measured value and reference range."

    if "BUN" in query_upper:
        if is_low():
            return (
                "[BUN] Low BUN may be associated with reduced protein intake, liver dysfunction, or overhydration. "
                "Interpret with albumin, liver function, and diet history."
            )
        if is_high():
            return (
                "[BUN] High BUN may suggest dehydration, renal insufficiency, gastrointestinal bleeding, "
                "or high protein catabolism. Interpret with creatinine, urine specific gravity, and hydration status."
            )
        return "[BUN] BUN abnormality detected. Interpret with the measured value and reference range."

    if "CREA" in query_upper or "CREATININE" in query_upper:
        if is_high():
            return (
                "[Creatinine] High creatinine may suggest reduced GFR, dehydration, or renal disease. "
                "Interpret with BUN, SDMA, urinalysis, and hydration status."
            )
        if is_low():
            return (
                "[Creatinine] Low creatinine may reflect low muscle mass or dilutional effects. "
                "Interpret with body condition, hydration, and other renal markers."
            )

    if "ALP" in query_upper:
        if is_high():
            return (
                "[ALP] ALP elevation may suggest cholestasis, steroid induction, endocrine disease, "
                "or hepatobiliary disease. Interpret with GGT, bilirubin, ALT, and ultrasound."
            )
        if is_low():
            return (
                "[ALP] Low ALP is usually less clinically specific; interpret with clinical context "
                "and the rest of the chemistry panel."
            )

    if "GGT" in query_upper:
        if is_high():
            return (
                "[GGT] GGT elevation supports cholestasis or biliary disease when interpreted with ALP, "
                "bilirubin, ALT, and ultrasound."
            )
        if is_low():
            return (
                "[GGT] Low GGT is usually less clinically specific; interpret with clinical context "
                "and the rest of the chemistry panel."
            )

    return "[Guideline] No specific mock guideline found for this abnormality."



def check_reference_ranges(metrics: Dict[str, float], species: str) -> tuple[bool, Dict[str, str]]:
    """
    Checks metrics against species-specific reference ranges.
    Returns (is_anomalous, details).
    """
    # Comprehensive reference ranges
    refs = {
        "Dog": {
            "ALT": (10, 100), "AST": (0, 50), "ALP": (0, 150), "GGT": (0, 14), "TBIL": (0.0, 0.4),
            "BUN": (7, 27), "CREA": (0.5, 1.8), "PHOS": (2.5, 6.8), "CA": (9.0, 11.5),
            "TP": (5.2, 8.2), "ALB": (2.6, 4.0), "GLU": (70, 120), "LIP": (10, 160),
            "WBC": (6.0, 17.0), "RBC": (5.5, 8.5), "HCT": (37, 55), "PLT": (175, 500)
        },
        "Cat": {"ALP": (14, 111), "ALT": (12, 130), "GGT": (0, 4), "BUN": (16, 36), "WBC": (5.5, 19.5)}
    }
    
    species_refs = refs.get(species, refs["Dog"])
    anomalies = {}
    is_anomalous = False
    
    for metric, value in metrics.items():
        if metric in species_refs:
            low, high = species_refs[metric]
            if value < low:
                anomalies[metric] = f"Low ({value} < {low})"
                is_anomalous = True
            elif value > high:
                anomalies[metric] = f"High ({value} > {high})"
                is_anomalous = True
                
    return is_anomalous, anomalies
