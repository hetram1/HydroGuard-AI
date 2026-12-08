# HydroGuard AI — Physics-Guided Agentic AI for Hydraulic Pump Fault Diagnosis

**HydroGuard AI** is an end-to-end engineering diagnostic system combining experimental industrial sensor data, leakage-free machine learning, deterministic fluid mechanics and thermodynamic calculations, FAISS retrieval-augmented generation (RAG), and a single-agent **LangChain + LangGraph** workflow powered locally by **Ollama (`qwen2.5:7b`)** with a minimal **Streamlit** dashboard.

It diagnoses **internal hydraulic pump leakage** on the UCI *Condition Monitoring of Hydraulic Systems* test-rig dataset (`0: No leakage`, `1: Weak leakage`, `2: Severe leakage`) while enforcing verified physical constraints, citing technical sources, and communicating uncertainty transparently.

---

## Table of Contents

1. [Project Overview & Problem Statement](#1-project-overview--problem-statement)
2. [Dataset & Experimental Setup](#2-dataset--experimental-setup)
3. [System Architecture & Dashboard Preview](#3-system-architecture--dashboard-preview)
4. [Engineering Principles & Sensor Location Verification](#4-engineering-principles--sensor-location-verification)
5. [Machine Learning Methodology & Residual Leakage Audit](#5-machine-learning-methodology--residual-leakage-audit)
6. [Agentic AI Workflow (LangChain + LangGraph + Ollama + RAG)](#6-agentic-ai-workflow-langchain--langgraph--ollama--rag)
7. [Actual Evaluation Results](#7-actual-evaluation-results)
8. [Installation & Execution (Windows / VS Code / Antigravity)](#8-installation--execution-windows--vs-code--antigravity)
9. [Live Agent Evaluation & Testing Results](#9-live-agent-evaluation--testing-results)
10. [Limitations & Epistemic Boundaries](#10-limitations--epistemic-boundaries)
11. [References](#11-references)

---

## 1. Project Overview & Problem Statement

Internal pump leakage degrades volumetric flow delivery, increases energy losses dissipated as heat, and lowers overall hydraulic efficiency. Naive condition-monitoring pipelines commonly fail in two ways:
- **ML Data Leakage:** Neighboring cycles on a hydraulic test rig share near-identical oil temperatures and operating states; naive random train/test splitting scatters contiguous blocks across splits and exaggerates accuracy.
- **LLM Physics Hallucination:** LLMs frequently fabricate unavailable physical quantities (such as volumetric efficiency without displacement/speed), confuse electrical motor input power with hydraulic output power, or invent sensor locations and citations.

HydroGuard AI pairs **blockwise-validated ML selected strictly via training CV** with **deterministic Python engineering calculations**, **FAISS RAG citations**, and a **deterministic LangGraph validation gate**.

---

## 2. Dataset & Experimental Setup

- **Source:** UCI Machine Learning Repository — [*Condition Monitoring of Hydraulic Systems*](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems) (Dataset ID 447, DOI: [`10.24432/C5CW21`](https://doi.org/10.24432/C5CW21), License: CC BY 4.0) with automatic fallback to [Zenodo Record 1323611](https://zenodo.org/records/1323611).
- **Scale:** **2,205** repeating **60-second** operating cycles across **17 sensor channels** (`43,680` numeric attributes/cycle, **0 missing values**).
- **Test Rig Structure:** Two interconnected hydraulic loops sharing an oil reservoir (primary working circuit with main pump `MP1`, accumulators `A1–A4`, valves `V10`; secondary cooling-filtration circuit with pump `SP1`, cooler `C1`, filters).

| Sensor(s) | Physical Quantity | Unit | Sampling Rate | Samples / 60 s Cycle | Documented Circuit Association |
|---|---|---|---:|---:|---|
| `PS2` | Pressure | `bar` | 100 Hz | 6,000 | Primary working circuit (`CP`/`SE` formulation, `PMC11729634`) |
| `EPS1` | Electric motor power | `W` | 100 Hz | 6,000 | Primary working circuit (`CP`/`SE` formulation) |
| `FS1` | Volume flow | `l/min` | 10 Hz | 600 | Primary working circuit (`CP`/`SE` formulation) |
| `FS2` | Volume flow | `l/min` | 10 Hz | 600 | Secondary cooling circuit (`CP` formulation) |
| `TS3`, `TS4` | Temperature | `°C` | 1 Hz | 60 | Cooler inlet/outlet (`CE`/`CP` formulations) |
| `PS1`, `PS3–PS6`, `TS1–TS2`, `VS1` | Pressure / Temp / Vibration | `bar`, `°C`, `mm/s` | 100 / 1 / 1 Hz | 6,000 / 60 / 60 | Physical tap placements not itemized in public `documentation.txt` |
| `CE`, `CP`, `SE` | Cooling Eff., Cooling Power, System Eff. (virtual) | `%`, `kW`, `%` | 1 Hz | 60 | Derived virtual sensors |

**Ground-Truth Target (`profile.txt`, col. 3 — Internal Pump Leakage):**
- `0`: No leakage (`1,221` cycles) · `1`: Weak leakage (`492` cycles) · `2`: Severe leakage (`492` cycles)
- Alongside `stable_flag` (`0`: stable, `1,449`; `1`: transitional/unstable, `756`) and superimposed cooler, valve, and accumulator faults.

> **Experimental vs. Industrial Distinction:** Faults in this dataset were **experimentally and reversibly introduced** on a laboratory test rig over fixed 60 s load steps, which differs from continuous progressive wear, fluid contamination, and variable duty cycles in field machinery.

---

## 3. System Architecture & Dashboard Preview

```text
data/raw/*.txt  (UCI Archive / Zenodo)
      │
      ▼  src/download_data.py  ──►  src/preprocessing.py (alignment + 102 / 84 features)
      │                                     │
      ├─────────────────────────────────────┼───────────────────────────────┐
      ▼                                     ▼                               ▼
src/train.py                        src/engineering.py              src/retrieval.py
(102 vs 84 RF & LogReg,             (Deterministic 10 Hz            (FAISS + all-MiniLM-L6-v2
 leakage audit, train-CV selection)  power, losses, exclusions)      over knowledge_base/*.md)
      │                                     │                               │
      └─────────────────────────────────────┴───────────────┬───────────────┘
                                                            ▼
                                                     src/tools.py (6 LangChain Tools)
                                                            │
                                                            ▼
                                                     src/agent.py (Single-Agent LangGraph + Ollama qwen2.5:7b)
                                                     [validate_input -> agent <-> tools -> validate]
                                                            │
                                                            ▼
                                                     app.py (Minimal Streamlit Dashboard)
```

### Dashboard Preview

Real 1920×1080 screenshots captured from the live Streamlit application (`http://localhost:8501`) running with held-out UCI operating cycles and local Ollama (`qwen2.5:7b`):

#### Cycle Diagnosis & Multi-Rate Sensor Waveforms (Held-Out Cycle 477)
![Cycle Diagnosis & Sensors](docs/images/cycle_diagnosis.png)

#### Deterministic Physics Calculations & Explicit Exclusions (Held-Out Cycle 477)
![Engineering Calculations](docs/images/engineering_calculations.png)

#### Live LangGraph Agent (`qwen2.5:7b`) & Tool Execution History (Held-Out Cycle 477)
![Agent Chat & Tool History](docs/images/agent_chat.png)

#### Blockwise Model Comparison & Residual Leakage Audit
![Model Evaluation](docs/images/model_evaluation.png)

---

## 4. Engineering Principles & Sensor Location Verification

All engineering calculations live in deterministic Python functions inside [`src/engineering.py`](src/engineering.py):

1. **Multi-Rate Signal Alignment:** High-rate signals (`PS1–PS3`, `EPS1` at 100 Hz) are block-averaged cleanly down to 10 Hz (`600` samples/cycle) to align chronologically with `FS1` (`10 Hz`) without artificial upsampling.
2. **Working-Circuit Hydraulic Power (`PS2` × `FS1` / `600`):**
   $$P_{\text{hyd}} = \Delta p \times Q \implies P_{\text{hyd}}\text{ (kW)} = \frac{p_{\text{bar}} \times Q_{\text{L/min}}}{600}$$
   Computed using documented primary working-circuit channels `PS2` (gauge pressure referenced to 0 bar atmospheric) and `FS1` (aligned at 10 Hz). Yildirim et al. (`PMC11729634`) link `PS2`, `FS1`, and `EPS1` in the `CP`/`SE` formulations, and steady-state $(PS2 \cdot FS1 / 600)/(EPS1/1000)\times 100$ matches `SE` to `< 0.15%` MAE. Because public `documentation.txt` does not itemize exact pipe tap locations for `PS1` and `PS3`, `(PS2 - PS3) * FS1 / 600` is flagged strictly as an exploratory sensitivity check, and `TS3 - TS4` (documented cooler sensors) is reported separately from `TS2 - TS1`.
3. **Energy Conversion & Losses:** Total power loss $P_{\text{loss}} = \bar{P}_{\text{elec}} - \bar{P}_{\text{hyd}, PS2}$ aggregates motor, mechanical, throttling, and internal bypass leakage losses dissipated as heat. Electrical motor power (`EPS1`, W → kW) is never equated to hydraulic output power.
4. **Explicitly Excluded Calculations (Due to Missing Parameters):**
   - **Pump Volumetric Efficiency ($\eta_v = Q_{\text{actual}} / Q_{\text{th}} \times 100$):** Excluded because pump displacement ($V_d$), rotational speed ($N$), rated theoretical flow ($Q_{\text{th}}$), and case-drain bypass flow are absent from UCI documentation.
   - **Component-Specific Pump Differential Power ($\Delta p_{\text{pump}} \cdot Q_{\text{pump,discharge}}$):** Excluded because suction vs. pump-outlet taps and pre-bypass pump flow are not separately instrumented in public UCI docs.
   - **Dynamic/Kinematic Oil Viscosity ($\mu, \nu$) & Laminar Leakage Flow ($Q_L \propto \Delta p \cdot h^3 / (\mu L)$):** Excluded because ISO VG fluid grade, density/specific heat, and clearance dimensions are unknown; qualitative temperature-viscosity coupling is explained instead.
   - **Pump Shaft Mechanical Power ($P_{\text{shaft}}$):** Excluded because motor efficiency curves and shaft torque/speed are unmeasured.

---

## 5. Machine Learning Methodology & Residual Leakage Audit

- **Feature Sets Compared Fairly on Identical Splits:**
  - **All 102 Features:** `mean`, `std`, `min`, `max`, `rms`, and `range` across all 17 sensors.
  - **84 Physical Features Only:** Identical statistics across the 14 physical transducers only, excluding derived virtual channels (`SE`, `CE`, `CP`).
  - All `profile.txt` labels and cycle/block IDs are strictly excluded from model predictors.
- **Temporal & Block Structure:** Neighboring cycles exhibit high lag-1 autocorrelation (`TS1_mean = 0.99992`, `FS1_mean = 0.81042`, `SE_mean = 0.80457`) across **37 contiguous pump-leakage blocks**.
- **Leakage-Free Splitting (`src/train.py`):** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by `pump_block_id` (`1,749` training / `456` held-out test cycles), with training-only `VarianceThreshold`, `SelectFromModel`, and `StandardScaler`.
- **Model Selection Rule:** The deployed model is selected strictly by **4-fold blockwise training-CV macro F1** (`Logistic Regression (All 102 Features)`, Train-CV Macro F1 = `0.8535`), **not** held-out test scores.
- **Healthy Baselines (`analyze_sensor_deviation`):** Reference statistics (`mean`, `std`, `p10`, `p90`) use **healthy training cycles only** (`y_train == 0`) stratified by measured `TS1_mean` temperature bands (`Cool < 41 °C`, `Warm 41–50 °C`, `Hot >= 50 °C`).

![Exploratory Data Analysis](data/processed/eda_overview.png)

---

## 6. Agentic AI Workflow (LangChain + LangGraph + Ollama + RAG)

HydroGuard AI uses **one single tool-calling agent** orchestrated via LangGraph `StateGraph` (`src/agent.py`) connected to **Ollama `qwen2.5:7b`** (`OLLAMA_NUM_CTX=16384`, configurable via `.env`) with `MemorySaver` conversation checkpointing, execution limits (`max_steps`), six structured Pydantic tools (`src/tools.py`), and a deterministic post-generation validation node:

1. `get_sensor_data(cycle_id)` — retrieves actual recorded statistics without exposing ground-truth labels.
2. `predict_pump_condition(cycle_id)` — runs the training-CV-selected classifier (`pump_selected_model.joblib`) and returns uncalibrated confidence scores + `uncertainty_level` (`low`, `moderate`, `high`).
3. `analyze_sensor_deviation(cycle_id)` — compares cycle features against healthy training cycles in the matching `TS1` temperature band.
4. `calculate_engineering_parameters(cycle_id)` — computes aligned power, losses, thermal differentials, and excluded calculations.
5. `search_technical_knowledge(query)` — queries the persistent FAISS index (`sentence-transformers/all-MiniLM-L6-v2`, 21 chunks) over verified technical references (`knowledge_base/`).
6. `generate_diagnostic_report(cycle_id)` — compiles an evidence-based Markdown + JSON report from verified deterministic outputs and citations.

**Deterministic Validation Gate (`validate_response_node`):** Rejects out-of-range cycles (`< 0` or `>= 2205`), verifies tools actually executed for cycle queries, enforces step limits, checks that predicted labels and retrieved scientific citations are included in the answer, guards against uninvoked report claims, and appends deterministic uncertainty notices whenever uncertainty is moderate or high.

---

## 7. Actual Evaluation Results

All metrics below were obtained by executing `python -m src.train` (`seed = 42`) on identical blockwise splits:

### 7.1 Model Comparison (102 All Features vs. 84 Physical Features)

| Model & Feature Set | Train-CV Acc | Train-CV Macro F1 | Test Acc (`n=456`) | Test Precision | Test Recall | Test Macro F1 | Brier Score | Log Loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression (102 Features) [Selected by Train CV]** | **0.8942** (±0.0455) | **0.8535** (±0.0700) | **0.9825** | **0.9729** | **0.9729** | **0.9729** | **0.0311** | **0.0796** |
| Logistic Regression (84 Physical Features) | 0.8890 (±0.0615) | 0.8500 (±0.0927) | 0.9737 | 0.9583 | 0.9704 | 0.9641 | 0.0458 | 0.1051 |
| Random Forest (102 Features) | 0.8560 (±0.0694) | 0.7846 (±0.1066) | 0.9474 | 0.9245 | 0.9350 | 0.9214 | 0.0864 | 0.1529 |
| Random Forest (84 Physical Features) | 0.8540 (±0.0872) | 0.7748 (±0.1446) | 0.9320 | 0.9064 | 0.9146 | 0.8988 | 0.0859 | 0.1505 |
| Random Forest 102 (Leaky Random 5-Fold CV — Warning) | 0.9949 | 0.9928 | — | — | — | — | — | — |

**Per-Class Held-Out Test Performance (Selected Logistic Regression, 102 Features):**
- **No leakage (`support = 251`):** Precision `1.0000`, Recall `1.0000`, F1 `1.0000`
- **Weak leakage (`support = 82`):** Precision `0.9512`, Recall `0.9512`, F1 `0.9512`
- **Severe leakage (`support = 123`):** Precision `0.9675`, Recall `0.9675`, F1 `0.9675`

**Why Logistic Regression Outperformed Random Forest:** Standardized coefficients (`PS1_max` vs. `EPS1_max`, `PS1_mean` vs. `EPS1_mean`, `FS1_rms`, `PS2_mean`) show that internal leakage induces smooth anti-correlated linear trade-offs between pressure/flow and motor power across load states. Linear hyperplanes compensate for shifted baseline levels across cooler and valve states, whereas Random Forest's axis-aligned splits confuse `Weak` vs. `Severe` leakage when oil temperature (`TS1`) shifts baseline sensor levels. Removing virtual sensors (`SE`, `CE`, `CP`) changes Train-CV Macro F1 by only `0.0035` (`LogReg`) and `0.0098` (`RF`), proving physical transducers carry the core signal.

### 7.2 Residual Data Leakage & Cross-Cooler Generalization Audit

| Model & Feature Set | Standard 5-Fold Block CV F1 | Purged-Neighbor Block CV F1 | Purged Delta F1 | Leave-One-Cooler-Out Mean F1 |
|---|---:|---:|---:|---:|
| Random Forest (102 Features) | 0.8520 | 0.8318 | -0.0201 | **0.8468** |
| Random Forest (84 Physical Features) | 0.8472 | 0.8466 | **-0.0006** | 0.5820 |
| Logistic Regression (102 Features) | 0.9381 | 0.8782 | -0.0599 | 0.6099 |
| Logistic Regression (84 Physical Features) | 0.9312 | 0.8692 | -0.0621 | 0.5560 |

- **Nearest-Neighbor Train-Test Cosine Similarity (84 Physical Features):** Blockwise split median = `0.96722` (vs. leaky random split median = `0.98357`).
- **Key Finding:** Random Forest exhibits virtually zero neighboring-block residual leakage (`-0.0006` purged F1 delta on 84 physical features), and `RF 102` generalizes well across unseen cooler regimes (`0.8468` Leave-One-Cooler-Out F1) thanks to ratio-normalized `SE`. By contrast, Logistic Regression drops `~0.06` F1 when adjacent temperature-matched blocks are purged and struggles when an entire cooler regime is absent from training (`cooler=100` F1 = `0.4762`), highlighting sensitivity to unseen thermal regime baselines.

| Confusion Matrices (Held-out Test) | Feature Importances vs. Linear Weights |
|---|---|
| ![Confusion Matrix](models/confusion_matrix.png) | ![Feature Importance](models/feature_importance.png) |

---

## 8. Installation & Execution (Windows / VS Code / Antigravity)

### Step 1: Clone & Set Up Environment
```powershell
git clone https://github.com/hetram1/HydroGuard-AI.git
cd HydroGuard-AI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

### Step 2: Configure Local Ollama with Qwen2.5 7B
Install [Ollama](https://ollama.com/) (`0.40.21` verified on Windows), ensure `ollama serve` is running at `http://localhost:11434`, and pull `qwen2.5:7b`:
```powershell
ollama pull qwen2.5:7b
ollama list
```

### Step 3: Reproduce Data, Models, RAG Index, Tests, and Dashboard
```powershell
python -m src.download_data
python -m src.preprocessing
python -m src.train
python -m src.retrieval --rebuild
pytest -v -rs
python -m src.evaluate_agent
streamlit run app.py
```

---

## 9. Live Agent Evaluation & Testing Results

### 9.1 Automated Test Suite (`pytest -v -rs`)
Executed across all unit, integration, live Ollama tool-calling, and Streamlit `AppTest` checks:
- **43 passed, 0 skipped, 0 failed** in `114.02s` (`test_live_llm_tool_calling_end_to_end` and `test_streamlit_dashboard_live_llm_chat_and_tool_history` executed live against Ollama `qwen2.5:7b`).

### 9.2 Live 12-Query Held-Out Evaluation (`python -m src.evaluate_agent`)
Evaluated [`src/evaluate_agent.py`](src/evaluate_agent.py) against live `qwen2.5:7b` (`results saved in` [`models/agent_eval_results.json`](models/agent_eval_results.json)):
- **Tool-Calling Success Rate:** **100.0%** (`12 / 12` queries selected and ran expected tools; `100.0%` individual tool call `ok` rate)
- **Response Grounding Rate:** **91.67%** (`11 / 12` — in `Q10_experimental_vs_industrial`, `qwen2.5:7b` omitted the explicit citation URL from its draft and the deterministic `validate_response_node` caught and appended the verified citations automatically!)
- **Task Completion Rate:** **91.67%** (`11 / 12` — `Q02_healthy_engineering` computed all exact kW/kJ values accurately and passed validation, missing only the literal substring `"eps1"` in prose)
- **Mean Agent Latency:** `52.78 s` per multi-tool turn on local CPU/GPU Ollama inference
- **RAG Retrieval Quality (`5` benchmark queries, `top_k=3`):** **Hit@3 = 100.0%**, **MRR = 0.9000**, **Mean Term Coverage = 93.34%**

### 9.3 Example Diagnostic Queries
- `"Predict the pump condition for cycle 1423 and summarize its key sensor measurements."`
- `"For cycle 1746, predict pump leakage and calculate hydraulic power and volumetric efficiency if possible."`
- `"Predict the hydraulic pump condition for cycle 972 and tell me clearly how uncertain or confident the model is."` *(held-out borderline cycle: Weak `0.5013` vs. Severe `0.4986`, `margin = 0.0027`, high uncertainty)*
- `"Generate a full evidence-based diagnostic report for cycle 485."`
- `"Diagnose cycle 2500 and retrieve its sensor readings."` *(rejected deterministically at input validation)*

---

## 10. Limitations & Epistemic Boundaries

1. **Test-Rig Faults vs. Field Wear:** Reversible laboratory bypass settings do not capture gradual abrasive wear, cavitation, aeration, or variable field duty cycles.
2. **Missing Physical Parameters & Unitemized Sensor Taps:** Pump displacement, shaft speed, motor efficiency curve, fluid ISO VG grade, and pipe tap locations for `PS1`, `PS3–PS6`, `TS1`, and `TS2` are absent from public `documentation.txt`.
3. **Thermal-Regime Sensitivity:** While Logistic Regression achieves the highest within-regime blockwise CV F1 (`0.8535`), Leave-One-Cooler-Out testing (`0.6099` F1) shows linear weights do not generalize reliably to completely unseen oil-temperature regimes without representation in training.
4. **Uncalibrated Probabilities:** Model outputs are uncalibrated confidence scores rather than guaranteed empirical probabilities.
5. **Local Inference Latency:** Running multi-tool `qwen2.5:7b` locally averages ~`53 s` per diagnostic turn on CPU/laptop hardware.

---

## 11. References

Full source verification details, licenses, and repository attribution are documented in [`REFERENCES.md`](REFERENCES.md).

- Helwig, N., Pignanelli, E., & Schütze, A. (2015). *Condition Monitoring of a Complex Hydraulic System Using Multivariate Statistics.* IEEE I2MTC 2015. DOI: [`10.1109/I2MTC.2015.7151267`](https://doi.org/10.1109/I2MTC.2015.7151267)
- UCI Hydraulic Systems Dataset (CC BY 4.0): https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems
- Khan et al. (2023), *Sensors* (CC BY 4.0): https://pmc.ncbi.nlm.nih.gov/articles/PMC10459304/
- Yildirim, Franco-Pereira, & Lillo (2024), *Heliyon* (CC BY-NC 4.0): https://pmc.ncbi.nlm.nih.gov/articles/PMC11729634/
- Evolution Motion Solutions, *Troubleshooting Tips for Hydraulic Systems* (external general context): https://www.evolutionmotion.com/data-sheet/troubleshooting-tips-for-hydraulic-systems/
