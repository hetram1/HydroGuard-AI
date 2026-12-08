# HydroGuard AI — Physics-Guided Agentic AI for Hydraulic Pump Fault Diagnosis

**HydroGuard AI** is an end-to-end engineering diagnostic system combining experimental industrial sensor data, leakage-free machine learning, deterministic fluid mechanics and thermodynamic calculations, FAISS retrieval-augmented generation (RAG), and a single-agent **LangChain + LangGraph** workflow with a minimal **Streamlit** dashboard.

It is designed to diagnose **internal hydraulic pump leakage** on the UCI *Condition Monitoring of Hydraulic Systems* test-rig dataset (`0: No leakage`, `1: Weak leakage`, `2: Severe leakage`) while enforcing strict physical constraints and communicating uncertainty transparently.

---

## Table of Contents

1. [Project Overview & Problem Statement](#1-project-overview--problem-statement)
2. [Dataset & Experimental Setup](#2-dataset--experimental-setup)
3. [System Architecture](#3-system-architecture)
4. [Engineering & Scientific Principles](#4-engineering--scientific-principles)
5. [Machine Learning Methodology](#5-machine-learning-methodology)
6. [Agentic AI Workflow (LangChain + LangGraph + RAG)](#6-agentic-ai-workflow-langchain--langgraph--rag)
7. [Actual Evaluation Results](#7-actual-evaluation-results)
8. [Installation & Execution (Windows / VS Code / Antigravity)](#8-installation--execution-windows--vs-code--antigravity)
9. [Example Queries & Testing Results](#9-example-queries--testing-results)
10. [Limitations & Epistemic Boundaries](#10-limitations--epistemic-boundaries)
11. [References](#11-references)

---

## 1. Project Overview & Problem Statement

Internal pump leakage degrades volumetric flow delivery, increases energy losses dissipated as heat, and lowers overall hydraulic efficiency. Simply applying a black-box classifier or allowing an LLM to speculate on raw numbers creates two major failure modes in engineering diagnostics:
- **ML Data Leakage:** Neighboring cycles on a hydraulic test rig share near-identical oil temperatures and operating states; naive random train/test splitting leaks contiguous blocks across splits and exaggerates accuracy.
- **LLM Physics Hallucination:** LLMs frequently perform invalid arithmetic, fabricate unavailable physical parameters (such as volumetric efficiency without displacement/speed), or confuse electrical motor input power with hydraulic output power.

HydroGuard AI solves both problems by pairing **blockwise-validated machine learning** with **deterministic Python engineering functions**, **verified RAG citations**, and a **deterministic LangGraph validation gate**.

---

## 2. Dataset & Experimental Setup

- **Source:** UCI Machine Learning Repository — [*Condition Monitoring of Hydraulic Systems*](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems) (Dataset ID 447, DOI: [`10.24432/C5CW21`](https://doi.org/10.24432/C5CW21), License: CC BY 4.0) with automatic fallback to [Zenodo Record 1323611](https://zenodo.org/records/1323611).
- **Scale:** **2,205** repeating **60-second** operating cycles across **17 sensor channels** (`43,680` numeric attributes/cycle, **0 missing values**).
- **Test Rig Structure:** Two interconnected hydraulic loops sharing an oil reservoir—a primary working circuit (main pump `MP1`, accumulators `A1–A4`, valves) and a secondary cooling-filtration circuit (pump `SP1`, cooler `C1`, filters).

| Sensor(s) | Physical Quantity | Unit | Sampling Rate | Samples / 60 s Cycle |
|---|---|---|---:|---:|
| `PS1–PS6` | Pressure | `bar` | 100 Hz | 6,000 |
| `EPS1` | Electric motor power | `W` | 100 Hz | 6,000 |
| `FS1–FS2` | Volume flow | `l/min` | 10 Hz | 600 |
| `TS1–TS4` | Temperature | `°C` | 1 Hz | 60 |
| `VS1` | Vibration | `mm/s` | 1 Hz | 60 |
| `CE` | Cooling efficiency (virtual) | `%` | 1 Hz | 60 |
| `CP` | Cooling power (virtual) | `kW` | 1 Hz | 60 |
| `SE` | Efficiency factor (virtual) | `%` | 1 Hz | 60 |

**Ground-Truth Target (`profile.txt`, col. 3 — Internal Pump Leakage):**
- `0`: No leakage (`1,221` cycles)
- `1`: Weak leakage (`492` cycles)
- `2`: Severe leakage (`492` cycles)
- Alongside `stable_flag` (`0`: stable, `1,449` cycles; `1`: transitional/unstable, `756` cycles) and superimposed faults on the cooler, valve, and accumulators.

> **Experimental vs. Industrial Distinction:** Faults in this dataset were **experimentally and reversibly introduced** on a laboratory test rig (e.g., controlled bypass orifice states) over fixed 60 s load steps, which differs from continuous progressive wear, contamination, and variable duty cycles in field machinery.

---

## 3. System Architecture

```text
data/raw/*.txt  (UCI Archive / Zenodo)
      │
      ▼  src/download_data.py  ──►  src/preprocessing.py (alignment + 102 features)
      │                                     │
      ├─────────────────────────────────────┼───────────────────────────────┐
      ▼                                     ▼                               ▼
src/train.py                        src/engineering.py              src/retrieval.py
(Blockwise RF + LogReg +            (Deterministic 10 Hz            (FAISS + all-MiniLM-L6-v2
 healthy thermal baselines)          power, losses, exclusions)      over knowledge_base/*.md)
      │                                     │                               │
      └─────────────────────────────────────┴───────────────┬───────────────┘
                                                            ▼
                                                     src/tools.py (6 LangChain Tools)
                                                            │
                                                            ▼
                                                     src/agent.py (Single-Agent LangGraph)
                                                     [validate_input -> agent <-> tools -> validate]
                                                            │
                                                            ▼
                                                     app.py (Minimal Streamlit Dashboard)
```

---

## 4. Engineering & Scientific Principles

All engineering calculations live in deterministic Python functions inside [`src/engineering.py`](src/engineering.py), never inside LLM text generation:

1. **Multi-Rate Signal Alignment:** High-rate signals (`PS1–PS3`, `EPS1` at 100 Hz) are block-averaged cleanly down to 10 Hz (`600` samples/cycle) to align chronologically with `FS1` (`10 Hz`) without artificial upsampling.
2. **Working-Circuit Hydraulic Power:**
   $$P_{\text{hyd}} = \Delta p \times Q \implies P_{\text{hyd}}\text{ (kW)} = \frac{p_{\text{bar}} \times Q_{\text{L/min}}}{600}$$
   Computed using aligned working-circuit pressure `PS2` (gauge pressure reference) and working flow `FS1` (validated against the dataset's virtual System Efficiency `SE`, which matches $(P_{\text{hyd}, PS2} / P_{\text{elec}}) \times 100$ during steady load steps). Electrical motor input power (`EPS1`, W → kW) is kept strictly distinct from hydraulic power.
3. **Energy Conversion & Thermodynamic Losses:** Total power loss $P_{\text{loss}} = \bar{P}_{\text{elec}} - \bar{P}_{\text{hyd}, PS2}$ aggregates motor, mechanical, throttling (`PS1 - PS2`), and internal bypass leakage losses dissipated as heat into the oil (`TS1–TS4`, cooler rejection `CP`).
4. **Explicitly Excluded Calculations (Due to Missing Parameters):**
   - **Volumetric Efficiency ($\eta_v = Q_{\text{actual}} / Q_{\text{th}} \times 100$):** Excluded because pump geometric displacement ($V_d$), rotational speed ($N$), rated theoretical flow ($Q_{\text{th}}$), and case-drain flow are not provided in the UCI documentation.
   - **Oil Viscosity ($\mu, \nu$) & Laminar Leakage Flow ($Q_L \propto \Delta p \cdot h^3 / (\mu L)$):** Excluded because ISO VG oil grade, fluid property tables, and internal clearance dimensions are unavailable. Qualitative temperature-viscosity coupling is explained instead.
   - **Pump Shaft Mechanical Power ($P_{\text{shaft}}$):** Excluded because motor efficiency curves and shaft torque/speed are unmeasured.

---

## 5. Machine Learning Methodology

- **Features (`102` total):** `mean`, `std`, `min`, `max`, `rms`, and `range` across all 17 sensors. All `profile.txt` labels and cycle/block identifiers are strictly excluded from `FEATURE_COLUMNS`.
- **Temporal & Block Correlation Finding:** Neighboring cycles show strong lag-1 autocorrelation (`TS1_mean = 0.99992`, `FS1_mean = 0.81042`, `SE_mean = 0.80457`) across **37 contiguous pump-leakage experimental blocks**.
- **Leakage-Free Splitting (`src/train.py`):** Uses `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by `pump_block_id`, keeping entire experimental blocks together (`1,749` training / `456` held-out test cycles) with all three classes and all three cooler regimes represented in both splits.
- **Training-Only Preprocessing & Feature Selection:** `VarianceThreshold` and `SelectFromModel` (and `StandardScaler` for Logistic Regression) are fitted inside `scikit-learn` `Pipeline` objects strictly on training folds.
- **Healthy Baselines (`analyze_sensor_deviation`):** Reference statistics (`mean`, `std`, `p10`, `p90`) are computed strictly from healthy training cycles (`pump_leakage == 0`) stratified by measured oil temperature `TS1_mean` (`Cool < 41 °C`, `Warm 41–50 °C`, `Hot >= 50 °C`)—never reading test labels.
- **Probability Interpretation:** Predicted probabilities are reported as uncalibrated Random Forest class vote fractions / confidence scores, evaluated alongside multi-class Brier score and log-loss.

![Exploratory Data Analysis](data/processed/eda_overview.png)

---

## 6. Agentic AI Workflow (LangChain + LangGraph + RAG)

HydroGuard AI uses **one single ReAct/tool-calling agent** orchestrated by a LangGraph `StateGraph` (`src/agent.py`) with `MemorySaver` conversation checkpointing, execution limits (`max_steps`), structured Pydantic tool schemas (`src/tools.py`), and a deterministic validation node:

1. `get_sensor_data(cycle_id)` — retrieves actual measured statistics without exposing ground-truth labels.
2. `predict_pump_condition(cycle_id)` — executes the saved Random Forest pipeline and computes confidence scores + `uncertainty_level` (`low`, `moderate`, `high`).
3. `analyze_sensor_deviation(cycle_id)` — compares cycle features against healthy training cycles in the matching `TS1` temperature band.
4. `calculate_engineering_parameters(cycle_id)` — computes aligned hydraulic/electric power, losses, thermal deltas, and reports excluded calculations.
5. `search_technical_knowledge(query)` — queries the persistent FAISS vector store (`sentence-transformers/all-MiniLM-L6-v2`) over verified technical references (`knowledge_base/`).
6. `generate_diagnostic_report(cycle_id)` — compiles a structured Markdown + JSON report from verified deterministic outputs and citations.

**Deterministic Validation Gate (`validate` node):** Verifies cycle bounds (`0–2204`), catches tool errors, enforces step limits, flags ungrounded responses if no tools were called for a cycle query, and appends an explicit uncertainty notice when model uncertainty is moderate or high.

---

## 7. Actual Evaluation Results

All results below were measured directly by executing `python -m src.train` (`seed = 42`):

| Model & Evaluation Protocol | Accuracy | Macro Precision | Macro Recall | Macro F1 | Brier Score | Log Loss |
|---|---:|---:|---:|---:|---:|---:|
| **Random Forest (Held-out Blockwise Test, `n=456`)** | **0.9474** | **0.9245** | **0.9350** | **0.9214** | **0.0864** | **0.1529** |
| **Logistic Regression Baseline (Held-out Blockwise Test, `n=456`)** | **0.9825** | **0.9729** | **0.9729** | **0.9729** | **0.0311** | **0.0796** |
| Random Forest (4-Fold Blockwise Train CV Mean) | 0.8560 (±0.0694) | — | — | 0.7846 (±0.1066) | — | — |
| Logistic Regression (4-Fold Blockwise Train CV Mean) | 0.8942 (±0.0455) | — | — | 0.8535 (±0.0700) | — | — |
| Random Forest (Leaky Random 5-Fold CV — Methodological Comparison) | 0.9949 | — | — | 0.9928 | — | — |

**Per-Class Held-Out Test Performance (Random Forest):**
- **No leakage (`support = 251`):** Precision `1.0000`, Recall `1.0000`, F1 `1.0000`
- **Weak leakage (`support = 82`):** Precision `0.7736`, Recall `1.0000`, F1 `0.8723`
- **Severe leakage (`support = 123`):** Precision `1.0000`, Recall `0.8049`, F1 `0.8919`

**Top 5 Random Forest Features (Training Split Only):** `FS1_rms` (`0.1465`), `SE_rms` (`0.1458`), `FS1_mean` (`0.1236`), `SE_mean` (`0.0931`), `SE_std` (`0.0714`). Logistic Regression generalizes slightly better across temperature regimes because linear combinations smoothly adjust for oil-temperature baseline shifts (`TS1`), whereas Random Forest splits along axis-aligned thresholds.

| Confusion Matrices (Held-out Test) | Feature Importances (Top 15) |
|---|---|
| ![Confusion Matrix](models/confusion_matrix.png) | ![Feature Importance](models/feature_importance.png) |

---

## 8. Installation & Execution (Windows / VS Code / Antigravity)

### Step 1: Clone and Create Virtual Environment
```powershell
git clone https://github.com/hetram1/HydroGuard-AI.git
cd HydroGuard-AI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Step 2: Configure Environment Variables
```powershell
Copy-Item .env.example .env
```
By default `.env.example` targets local Ollama (`LLM_PROVIDER=ollama`, `LLM_MODEL=qwen2.5:7b`, `OLLAMA_BASE_URL=http://localhost:11434`).

### Step 3: Optional Local LLM Setup via Ollama (for Interactive Chat)
1. Install [Ollama](https://ollama.com/) (on Windows, set `OLLAMA_MODELS=D:\OllamaModels` if your `C:` drive has limited space).
2. Pull a tool-calling model and verify the server:
   ```powershell
   ollama pull qwen2.5:7b
   ollama serve
   ```
*(Alternatively, set `LLM_PROVIDER=openai_compatible`, `OPENAI_BASE_URL`, `OPENAI_API_KEY`, and `LLM_MODEL` in `.env`.)*

### Step 4: Run the Reproducible Pipeline
```powershell
# 1. Download and validate official UCI dataset into data/raw/
python -m src.download_data

# 2. Preprocess 17 raw sensor matrices and save processed CSV + summary
python -m src.preprocessing

# 3. Train Random Forest + Logistic Regression baseline and save artifacts
python -m src.train

# 4. Build persistent FAISS vector index from knowledge_base/
python -m src.retrieval --rebuild

# 5. Launch the Streamlit diagnostic dashboard
streamlit run app.py
```

---

## 9. Example Queries & Testing Results

### Example Diagnostic Queries
- `"Diagnose hydraulic pump condition for held-out cycle 477 and generate a diagnostic report."`
- `"Compare sensor deviations and working-circuit hydraulic power for cycle 505, and explain why volumetric efficiency cannot be computed."`
- `"How does elevated tank oil temperature TS1 affect fluid viscosity and internal pump leakage?"`
- `"Diagnose cycle 2500"` *(triggers deterministic input validation rejecting out-of-range cycle IDs)*

### Automated Test Execution
Run the full automated test suite:
```powershell
.\.venv\Scripts\python.exe -m pytest -v -rs
```
**Observed Test Results (executed after final edits):**
- **39 passed, 1 skipped** in `23.97s` across:
  - Dataset verification, zip safety, multi-rate alignment, feature extraction, invalid cycle IDs (`tests/test_data_and_preprocessing.py`)
  - Blockwise split non-overlap, saved model metric reproduction, healthy training-only baselines (`tests/test_training_and_ml.py`)
  - Hydraulic power unit conversion, alignment checks, volumetric efficiency exclusion (`tests/test_engineering.py`)
  - FAISS RAG citation retrieval and all 6 LangChain tools on held-out test cycles `1423`, `975`, `477`, `505` (`tests/test_rag_and_tools.py`)
  - LangGraph multi-step tool loop, invalid input guard, tool error handling, `max_steps` limit, uncertainty validation gate, conversation memory (`tests/test_agent_workflow.py`)
  - Streamlit `AppTest` dashboard rendering (`tests/test_dashboard.py`)
- **Skipped (`1`):** `test_live_llm_tool_calling_end_to_end` — skipped cleanly because Ollama was not installed/running on `http://localhost:11434` in the local build environment (`[WinError 10061]`). Run `ollama serve` with `qwen2.5:7b` to execute live LLM end-to-end tool calling.

---

## 10. Limitations & Epistemic Boundaries

1. **Test-Rig Faults vs. Field Wear:** Reversible laboratory bypass settings do not capture gradual abrasive wear, cavitation, aeration, or site-specific duty cycles.
2. **Missing Physical Parameters:** Pump displacement, shaft speed, motor efficiency curve, case-drain flow, and ISO VG oil properties are absent from the UCI dataset; volumetric efficiency and viscosity are therefore intentionally excluded from numeric calculations.
3. **Multi-Fault Coupling:** Valve lag, accumulator gas loss, and cooler degradation simultaneously perturb pressure, flow, and temperature, causing overlap between `Weak leakage` and `Severe leakage`.
4. **Uncalibrated Probabilities:** Random Forest vote fractions indicate relative model confidence rather than guaranteed empirical probabilities.
5. **Live LLM Dependency:** Interactive agent chat requires a running Ollama server (`qwen2.5:7b`) or configured OpenAI-compatible API endpoint; deterministic diagnosis, engineering calculations, and evidence reports work completely offline without an LLM.

---

## 11. References

Full source verification details, licenses, and repository attribution are documented in [`REFERENCES.md`](REFERENCES.md).

- Helwig, N., Pignanelli, E., & Schütze, A. (2015). *Condition Monitoring of a Complex Hydraulic System Using Multivariate Statistics.* IEEE I2MTC 2015. DOI: [`10.1109/I2MTC.2015.7151267`](https://doi.org/10.1109/I2MTC.2015.7151267)
- UCI Hydraulic Systems Dataset (CC BY 4.0): https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems
- Khan et al. (2023), *Sensors* (CC BY 4.0): https://pmc.ncbi.nlm.nih.gov/articles/PMC10459304/
- Yildirim, Franco-Pereira, & Lillo (2024), *Heliyon* (CC BY-NC 4.0): https://pmc.ncbi.nlm.nih.gov/articles/PMC11729634/
- Evolution Motion Solutions, *Troubleshooting Tips for Hydraulic Systems* (external general context): https://www.evolutionmotion.com/data-sheet/troubleshooting-tips-for-hydraulic-systems/
