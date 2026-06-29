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

def mcp_guideline_search_mock(query: str) -> str:
    """
    Mock MCP (Model Context Protocol) tool to retrieve standard veterinary guidelines.
    """
    guidelines = {
        "ALP": "ACVIM Consensus: Significant ALP elevation in senior dogs warrants ultrasound to rule out Gallbladder Mucocele.",
        "ALT": "WSAVA Liver Guidelines: ALT > 2x upper limit indicates hepatocellular injury. Consider bile acids test.",
        "BUN": "IRIS Guidelines: Elevated BUN and Creatinine indicates potential renal staging. Rehydrate and retest.",
    }
    
    results = []
    for key, text in guidelines.items():
        if key.lower() in query.lower():
            results.append(text)
            
    if not results:
        return "No specific guidelines found for the given query."
    return " | ".join(results)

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
