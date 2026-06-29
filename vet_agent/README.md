# 🐾 Vet AI Assistant: A Human-in-the-Loop Clinical Decision Support System

## Overview
The **Vet AI Assistant** is a multi-agent system built using `LangGraph`, `Streamlit`, and Google's `Gemini 1.5 Pro`. It is designed to act as a "second opinion" for veterinarians by autonomously screening patient blood test results (Biochemistry and CBC), inferring potential diseases using LLMs, and cross-checking these inferences with statistical Bayesian models and standard veterinary guidelines.

This project was built for the **Kaggle AI Agents: Intensive Vibe Coding Capstone Project (Agents for Good Track)**.

## Key Features
- **Data Screening:** Checks values against comprehensive species-specific reference ranges.
- **Agentic Workflow:** Uses `LangGraph` conditional edges to route anomalous metrics to the reasoning LLM.
- **Human-in-the-Loop (HITL):** Graph execution is intentionally paused (`interrupt`) before report generation. A veterinarian must review and approve the AI's findings via the Streamlit UI, ensuring patient safety.
- **Explainability Tools:** Mocks an MCP implementation to pull clinical guidelines and uses a Bayesian probability tool for cross-referencing.
- **Multi-language Support:** UI is available in English and Japanese.

## Setup & Local Execution
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Set your Google API Key:
   ```bash
   export GOOGLE_API_KEY="your_api_key_here"
   ```
3. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```
   
4. Appendix (if necessary)

If you want to work this project through deploy, you could do this.

```shell
# 1. ログイン（ブラウザが開いて認証を求められます）
~/google-cloud-sdk/bin/gcloud auth login

# 2. プロジェクトの設定
~/google-cloud-sdk/bin/gcloud config set project Fuga


~/google-cloud-sdk/bin/gcloud run deploy vet-assistant-app \
--source . \
--region asia-northeast1 \
--allow-unauthenticated \
--set-env-vars GOOGLE_API_KEY="[YOUR_API_KEY]",GEMINI_MODEL="gemini-3.5-flash",GEMINI_FALLBACK_MODEL="gemini-3.1-flash-lite"
```

## 🛠 Troubleshooting & Learnings During Development
During the building and deployment of this agent to Google Cloud Run, we encountered several valuable learning moments:

### 1. Cloud Run Deployment & Authentication
- **Issue:** Attempting to run `gcloud auth login` via an automated headless background script failed because `gcloud` explicitly requires a TTY (keyboard input) for the OAuth verification code.
- **Solution:** Always run authentication manually in a standard terminal.

### 2. Google Cloud Billing Requirement
- **Issue:** `gcloud run deploy` failed with `FAILED_PRECONDITION: Billing account not found`.
- **Learning:** Even for services covered under the "Always Free" tier (like Cloud Run's generous 2 million requests/month), Google Cloud requires a valid billing account linked to the project to prevent spam. 

### 3. Missing Environment Variables on Cloud Run
- **Issue:** The app deployed successfully but fell back to its "PoC/Mock Mode" instead of calling Gemini.
- **Solution:** The `GOOGLE_API_KEY` was active locally but not passed to the Cloud Run container. Fixed dynamically without rebuilding the image by running:
  ```bash
  gcloud run services update vet-assistant-app --update-env-vars GOOGLE_API_KEY="your_api_key"
  ```

### 4. Dependency Management for Production
- **Issue:** The LLM failed to trigger with `ModuleNotFoundError: No module named 'langchain_google_genai'`.
- **Learning:** Local environments often have libraries installed globally or from previous projects. We had to strictly add `langchain-google-genai` to `requirements.txt` to ensure the Docker container built correctly.

### 5. Gemini API Model String Updates
- **Issue:** `404 NOT_FOUND` for `models/gemini-1.5-pro` when calling the API.
- **Learning:** Google API endpoints are frequently updated. The exact string `gemini-1.5-pro` was deprecated/unavailable in the specific API version used by the LangChain package. Updating the model initialization to `gemini-1.5-pro-latest` immediately resolved the issue.

## Why This Project Matters

Veterinarians often need to interpret many blood test values under time pressure. Abnormal values in biochemistry and CBC panels can suggest multiple possible conditions, and overlooking a subtle pattern may delay diagnosis or treatment planning.

The Vet AI Assistant is designed to reduce this cognitive burden by acting as a structured second-opinion system. It does not replace clinical judgment. Instead, it screens laboratory data, highlights abnormal findings, generates possible clinical interpretations, and requires a veterinarian to approve the reasoning before any final report is produced.

This makes the system especially suitable for the **Agents for Good** track: the goal is not automation for its own sake, but safer and more explainable decision support in a real-world healthcare-adjacent workflow.

---

## Agent Workflow

The system follows a multi-step agentic workflow:

```mermaid
flowchart TD
    A[Input Patient Data] --> B[Screen Blood Test Values]
    B --> C{Any Abnormal Findings?}
    C -- No --> D[Generate Normal Screening Summary]
    C -- Yes --> E[Clinical Reasoning Agent]
    E --> F[Bayesian Cross-check Tool]
    E --> G[MCP Guideline Search Mock]
    F --> H[Consolidate Findings]
    G --> H
    H --> I[Human-in-the-Loop Review]
    I --> J{Veterinarian Approval}
    J -- Approved --> K[Generate Final Clinical Report]
    J -- Needs Revision --> E
```

The workflow is implemented using `LangGraph`, allowing the system to maintain state, branch conditionally, and pause execution before safety-critical steps.

---

## Architecture

The project is organized around the following components:

```text
app.py                  # Streamlit user interface
agent/
  nodes.py              # LangGraph nodes for screening, reasoning, review, and reporting
  tools.py              # Bayesian checker and guideline search mock
  state.py              # Shared graph state definition
  graph.py              # LangGraph workflow construction
requirements.txt        # Python dependencies
.env.example            # Example environment variable configuration
README.md               # Project documentation
```

Core technologies:

* `LangGraph` for the agent workflow and human-in-the-loop control
* `Gemini 1.5 Pro` for clinical reasoning and report drafting
* `Streamlit` for the veterinarian-facing review interface
* Mock MCP-style guideline search for explainability
* Bayesian probability calculation for statistical cross-checking

---

## Human-in-the-Loop Safety Design

A key design principle of this project is that the AI should assist, not replace, a veterinarian.

Before the system generates a final medical-style report, graph execution is intentionally paused using a human-in-the-loop checkpoint. The veterinarian can review:

* Abnormal blood test values
* AI-generated possible interpretations
* Bayesian probability cross-checks
* Guideline-based supporting evidence
* Any uncertainty or limitations in the reasoning

Only after the veterinarian approves the intermediate findings does the system continue to final report generation.

This design helps prevent the system from silently producing unsupported or unsafe conclusions.

---

## Example Use Case

Example input:

```json
{
  "species": "dog",
  "age": 8,
  "sex": "female",
  "blood_test": {
    "ALT": 245,
    "ALP": 380,
    "BUN": 35,
    "CRE": 1.8,
    "WBC": 18000
  }
}
```

Example system behavior:

1. Detects abnormal liver, kidney, or inflammatory markers.
2. Sends the abnormal pattern to the clinical reasoning agent.
3. Cross-checks possible conditions using Bayesian likelihood logic.
4. Retrieves relevant guideline-like references through the MCP mock tool.
5. Pauses for veterinarian review.
6. Generates a final report only after approval.

---

## Limitations

This project is a prototype clinical decision support tool and is not intended for direct diagnosis or treatment decisions.

Current limitations include:

* Reference ranges are simplified and may not reflect every laboratory, breed, age group, or clinical context.
* The MCP guideline tool is currently implemented as a mock rather than a live medical database integration.
* Bayesian likelihood values are illustrative and should be replaced with validated clinical data before real-world use.
* The system only analyzes structured blood test inputs and does not yet incorporate imaging, physical examination findings, medical history, or medications.
* LLM-generated reasoning may contain errors and must always be reviewed by a qualified veterinarian.

---

## Safety Disclaimer

This application is for educational and research purposes only. It is not a medical device and should not be used as a substitute for professional veterinary diagnosis, treatment, or clinical judgment. All AI-generated outputs must be reviewed and validated by a licensed veterinarian.

---

## Future Improvements

Planned improvements include:

* Replacing the mock MCP guideline search with a real guideline retrieval system
* Adding support for more species and laboratory-specific reference ranges
* Improving Bayesian disease probability estimates using validated datasets
* Adding structured PDF or medical record export
* Supporting longitudinal comparison across multiple blood tests
* Adding audit logs for veterinarian approval and report revisions
* Improving deployment security using Google Secret Manager instead of plain environment variables
