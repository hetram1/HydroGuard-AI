<div align="center">

# HydroGuard AI

### Physics-Guided Agentic AI for Hydraulic Pump Fault Diagnosis

An industrial AI prototype that combines sensor-based fault classification, deterministic engineering calculations and evidence-grounded diagnostic agents to identify and explain internal hydraulic pump leakage.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Agentic_AI-087F8C?style=flat-square)
![Ollama](https://img.shields.io/badge/Ollama-Qwen2.5_7B-252525?style=flat-square)
![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-4267B2?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)

[Overview](#overview) · [Architecture](#system-architecture) · [Results](#evaluation-results) · [Dashboard](#dashboard) · [Quick Start](#quick-start) · [References](#references)

| Held-out accuracy | Held-out macro F1 | Experimental cycles | Automated tests |
| :---: | :---: | :---: | :---: |
| **98.25%** | **97.29%** | **2,205** | **43 passed** |

<sub>Reported results for the selected classifier and documented test run; see evaluation protocol and limitations below.</sub>

</div>

---

## Overview

Internal leakage in hydraulic pumps reduces useful flow delivery, contributes to energy losses and can degrade system performance. Conventional diagnostic systems may identify abnormal behavior without explaining the physical mechanisms behind it. Machine learning models can also overestimate generalization when temporally correlated experimental cycles are randomly distributed across training and test sets.

**HydroGuard AI** addresses these challenges through an integrated diagnostic workflow that combines supervised machine learning, fluid mechanics, thermal analysis, retrieval-augmented generation (RAG) and a local tool-calling AI agent.

The system classifies each recorded operating cycle into one of three leakage conditions:

| Class | Pump condition | Interpretation |
| :---: | --- | --- |
| `0` | No leakage | Healthy reference condition |
| `1` | Weak leakage | Experimentally induced intermediate leakage |
| `2` | Severe leakage | Experimentally induced higher leakage |

### Core capabilities

- **Group-aware fault classification:** compares Logistic Regression and Random Forest using 102 all-sensor features and 84 physical-sensor features; selects the deployed model using training cross-validation.
- **Physics-guided diagnosis:** computes time-aligned hydraulic power, electrical input, energy differences and temperature differentials with explicit assumptions and exclusions.
- **Context-aware anomaly analysis:** compares measurements with healthy training-cycle baselines in matching temperature regimes.
- **Agentic AI:** a single LangGraph agent dynamically invokes six structured diagnostic tools through locally hosted Qwen2.5-7B.
- **Evidence-grounded explanations:** retrieves technical passages and source citations using MiniLM embeddings and FAISS.
- **Responsible diagnostics:** discloses prediction uncertainty, validates cycle identifiers and checks tool execution, grounding and report claims.
- **Interactive dashboard:** provides cycle exploration, sensor visualizations, engineering results, agent chat and model evaluation through Streamlit.

> **Scope:** HydroGuard AI is a laboratory-data condition-monitoring and fault-diagnosis prototype. It supports maintenance decision-making but does not estimate remaining useful life (RUL), predict a future failure date or control industrial equipment.

## System Architecture

The architecture separates statistical learning, deterministic engineering and language-model reasoning. The LLM orchestrates tools and explains evidence; it does not replace the trained classifier or calculate physical quantities from unsupported assumptions.

```mermaid
flowchart TD
    subgraph OFF["01 · Offline data and model preparation"]
        A["UCI / Zenodo hydraulic dataset"] --> B["Download and validate"]
        B --> C["Per-cycle statistical feature extraction"]
        C --> D["Group-aware training and model selection"]
        D --> E["Selected model + evaluation metadata"]
        D --> F["Healthy training-cycle baselines"]
        B --> G["Raw multi-rate sensor signals"]
    end

    subgraph KB["02 · Technical knowledge"]
        H["Curated technical references"] --> I["Text chunking + MiniLM embeddings"]
        I --> J["Persistent FAISS index"]
    end

    subgraph DIAG["03 · Diagnostic services"]
        C --> K["Sensor statistics"]
        E --> L["Fault prediction and uncertainty"]
        F --> M["Temperature-matched deviation analysis"]
        C --> M
        G --> N["Deterministic engineering calculations"]
        J --> O["Technical evidence retrieval"]
        K --> P["Six structured LangChain tools"]
        L --> P
        M --> P
        N --> P
        O --> P
    end

    subgraph APP["04 · User interaction and orchestration"]
        Q["Streamlit dashboard"] --> R["LangGraph input validation"]
        R --> S["Local Qwen2.5-7B agent via Ollama"]
        S <--> P
        S --> T["Deterministic response validation"]
        T --> U["Diagnostic explanation / Markdown + JSON report"]
        U --> Q
    end
    K -. Direct dashboard access .-> Q
    L -.-> Q
    N -.-> Q

    classDef data fill:#E8F0FE,stroke:#3565A8,color:#17365D;
    classDef model fill:#E5F3EF,stroke:#25806D,color:#174C42;
    classDef ai fill:#F0EAFE,stroke:#7758A8,color:#422769;
    classDef validation fill:#FFF2DA,stroke:#B88726,color:#674A12;
    class A,B,C,G,H,I,J data;
    class D,E,F,K,L,M,N,O,P model;
    class Q,S,U ai;
    class R,T validation;
```

*Figure 1. Offline model preparation, physics and retrieval services, and online diagnostic orchestration. Arrows represent logical data flow rather than a fixed sequence of agent tool calls.*

## Dataset & Experimental Setup

| Property | Description |
| --- | --- |
| Dataset | [Condition Monitoring of Hydraulic Systems (UCI, ID 447)](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems) |
| DOI / license | [10.24432/C5CW21](https://doi.org/10.24432/C5CW21) · CC BY 4.0 |
| Fallback source | [Zenodo record 1323611](https://zenodo.org/records/1323611) |
| Operating cycles | 2,205 × 60 seconds |
| Channels | 17 (14 physical, 3 derived virtual) |
| Raw readings | 43,680 per cycle; 96,314,400 across the dataset |
| Missing values | None reported |
| Target | Internal pump leakage, column 3 of `profile.txt` |
| Other conditions | Cooler, valve and accumulator states; stability flag |

The experimental rig consists of a primary hydraulic working circuit and a secondary cooling and filtration circuit connected through a shared oil reservoir. Component faults were introduced experimentally and reversibly under repeated load cycles; the data therefore differs from long-term field degradation.

### Sensor inventory

| Channels | Measurement | Unit | Frequency | Samples per channel / cycle |
| --- | --- | --- | ---: | ---: |
| `PS1–PS6` | Pressure | bar | 100 Hz | 6,000 |
| `EPS1` | Electrical motor power | W | 100 Hz | 6,000 |
| `FS1–FS2` | Volume flow | L/min | 10 Hz | 600 |
| `TS1–TS4` | Temperature | °C | 1 Hz | 60 |
| `VS1` | Vibration | mm/s | 1 Hz | 60 |
| `CE` | Cooling efficiency (derived) | % | 1 Hz | 60 |
| `CP` | Cooling power (derived) | kW | 1 Hz | 60 |
| `SE` | System efficiency factor (derived) | % | 1 Hz | 60 |

The target distribution is 1,221 healthy cycles (55.38%), 492 weak-leakage cycles (22.31%) and 492 severe-leakage cycles (22.31%). The stability flag identifies 1,449 stable and 756 transitional/unstable cycles. Profile labels, cycle IDs and block IDs are not used as model predictors.

<details>
<summary><strong>Documented sensor associations and measurement boundaries</strong></summary>

| Channels | Supported association |
| --- | --- |
| `PS2`, `FS1`, `EPS1` | Primary working-circuit quantities supported by published derived-sensor formulations |
| `FS2` | Secondary cooling-circuit flow |
| `TS3`, `TS4` | Cooler inlet/outlet temperature channels |
| `PS1`, `PS3–PS6`, `TS1–TS2`, `VS1` | Exact physical tap placements are not itemized in the public dataset documentation |
| `CE`, `CP`, `SE` | Derived virtual sensor channels |

The implementation avoids inventing unverified pump suction/discharge locations. See [REFERENCES.md](REFERENCES.md) and the [engineering module](src/engineering.py) for source and calculation details.

</details>

## Machine Learning Methodology

### Feature engineering

Each channel is summarized independently at its original sampling frequency using six statistics: mean, standard deviation, minimum, maximum, root mean square (RMS) and range.

```mermaid
flowchart LR
    A["One 60-second cycle<br/>43,680 raw readings"] --> B["Six statistics per channel"]
    B --> C["17 channels<br/>102 features"]
    B --> D["14 physical channels<br/>84 features"]
    C --> E["Logistic Regression / Random Forest"]
    D --> E
    E --> F["Three-class leakage prediction"]
```

The two feature sets isolate the contribution of the derived channels `CE`, `CP` and `SE`. The all-channel representation reduces input dimensionality from 43,680 readings to 102 features per cycle, at the cost of discarding detailed temporal ordering and spectral information.

<details>
<summary><strong>Exploratory data analysis</strong></summary>

![Exploratory sensor and feature analysis](data/processed/eda_overview.png)

</details>

### Validation protocol and leakage mitigation

Consecutive cycles are strongly correlated; for example, the reported lag-1 autocorrelation of `TS1_mean` is 0.99992. Randomly separating neighboring observations may lead to optimistic validation results.

The preprocessing stage constructs 37 contiguous leakage blocks (`pump_block_id`). The training pipeline uses a five-fold `StratifiedGroupKFold` configuration with `shuffle=True` and `random_state=42` to establish a grouped holdout, followed by four-fold group-aware cross-validation within the training partition.

```mermaid
flowchart TD
    A["2,205 cycles / 37 contiguous blocks"] --> B["StratifiedGroupKFold · seed 42"]
    B --> C["Training partition<br/>1,749 cycles"]
    B --> D["Held-out test partition<br/>456 cycles"]
    C --> E["4-fold group-aware CV"]
    E --> F["Fit preprocessing within each training fold"]
    F --> G["Compare 4 model / feature configurations"]
    G --> H["Select by training CV macro F1"]
    H --> I["Refit selected pipeline on training partition"]
    I --> J["Evaluate on held-out test partition"]
    D --> J
    I --> K["pump_selected_model.joblib"]
```

**Model selection criterion:** mean training-CV macro F1, not held-out test accuracy. Learned feature selection and scaling are fitted within training folds using the appropriate pipeline components (`VarianceThreshold`, `SelectFromModel` and `StandardScaler`).

The grouping strategy reduces within-block contamination but does not guarantee independence between adjacent experimental blocks. Purged-neighbor and leave-one-cooler-out analyses explicitly investigate residual similarity and operating-regime generalization.

### Healthy reference baselines

Reference statistics (mean, standard deviation, 10th and 90th percentiles) are calculated exclusively from healthy training cycles. Comparisons use the measured `TS1_mean` regime:

| Regime | Mean temperature |
| --- | --- |
| Cool | < 41 °C |
| Warm | ≥ 41 °C and < 50 °C |
| Hot | ≥ 50 °C |

## Physics-Guided Engineering

The [engineering module](src/engineering.py) calculates diagnostic quantities deterministically in Python rather than asking the LLM to infer them.

```mermaid
flowchart LR
    A["Pressure / electrical power<br/>100 Hz"] --> B["Average blocks of 10 samples<br/>10 Hz"]
    C["Flow<br/>10 Hz"] --> D["Aligned 600-point signals"]
    B --> D
    D --> E["Hydraulic and electrical power"]
    E --> F["Energy and power difference"]
    G["Temperature channels<br/>1 Hz"] --> H["Thermal differentials"]
    F --> I["Diagnostic evidence"]
    H --> I
    J["Missing-parameter checks"] --> I
```

### Working-circuit hydraulic power

For aligned gauge pressure and volume flow measurements, the working-circuit power estimate is:

$$P_{\mathrm{hyd}}\;(\mathrm{kW}) = \frac{p_{\mathrm{bar}}\,Q_{\mathrm{L/min}}}{600}$$

The implementation uses `PS2` and `FS1`, consistent with published formulations of the derived channels. It is a working-circuit estimate, not a verified pump-component differential-power measurement. Pressure and electrical power are block-averaged from 100 Hz to 10 Hz before alignment with flow. An alternative `(PS2 − PS3)` calculation is exploratory only.

### Energy and power balance

$$P_{\mathrm{elec}}\;(\mathrm{kW}) = \frac{EPS1\;(\mathrm{W})}{1000}$$

$$E = \sum_{i=1}^{600}P_i\,\Delta t,\qquad \Delta t = 0.1\;\mathrm{s}$$

$$\Delta P = \overline{P}_{\mathrm{elec}} - \overline{P}_{\mathrm{hyd}}$$

The electrical-to-hydraulic power difference is a system-level indicator that can include motor, mechanical, throttling and internal bypass losses. It must not be interpreted as a direct measurement of internal leakage loss. Cooler temperature difference (`TS3 − TS4`) is reported separately from `TS2 − TS1`.

### Explicit physical boundaries

| Quantity not calculated | Required missing evidence |
| --- | --- |
| Pump volumetric efficiency | Pump displacement, rotational speed or theoretical flow |
| Pump-specific differential hydraulic power | Verified suction/discharge taps and pre-bypass discharge flow |
| Exact internal leakage rate | Direct leakage measurement or clearance geometry and fluid properties |
| Dynamic / kinematic viscosity | Fluid grade and relevant temperature-dependent properties |
| Shaft mechanical power | Torque and angular speed, or independently supported motor efficiency |

These exclusions are communicated to the agent and the dashboard rather than replaced by invented values.

## Agentic AI & Retrieval

HydroGuard AI implements a **single-agent, multi-tool** architecture using [LangGraph](https://github.com/langchain-ai/langgraph), LangChain, Ollama and Qwen2.5-7B. It does not fine-tune the LLM or employ multiple autonomous agents.

### Agent execution flow

```mermaid
flowchart TD
    A(["User diagnostic query"]) --> B["validate_input"]
    B --> C{"Cycle ID valid?"}
    C -->|No| X(["Return validation error"])
    C -->|Yes| D["Agent: Qwen2.5-7B"]
    D --> E{"Tool calls requested<br/>and execution budget available?"}
    E -->|Yes| F["Execute structured LangChain tools"]
    F --> G["Return tool results to agent state"]
    G --> D
    E -->|No / limit reached| H["validate_response_node"]
    H --> I["Grounding checks, citations,<br/>uncertainty and report-claim checks"]
    I --> J(["Diagnostic response"])
```

The graph maintains conversation state through `MemorySaver` checkpointing, records tool execution and applies configurable step limits. The local model context setting is configured through `.env` (documented `OLLAMA_NUM_CTX=16384`).

### Diagnostic tools

| Tool | Responsibility |
| --- | --- |
| `get_sensor_data(cycle_id)` | Retrieve measured sensor statistics without revealing ground-truth labels |
| `predict_pump_condition(cycle_id)` | Run the selected classifier and return confidence scores and uncertainty |
| `analyze_sensor_deviation(cycle_id)` | Compare measurements against temperature-matched healthy training baselines |
| `calculate_engineering_parameters(cycle_id)` | Calculate power, energy differences, thermal quantities and physical exclusions |
| `search_technical_knowledge(query)` | Retrieve relevant technical passages and citation metadata from FAISS |
| `generate_diagnostic_report(cycle_id)` | Assemble evidence-based Markdown and JSON diagnostic reports |

### Retrieval-augmented generation

```mermaid
flowchart LR
    subgraph INDEX["Index construction"]
        A["Curated Markdown<br/>knowledge_base/"] --> B["Text chunking"]
        B --> C["MiniLM embeddings"]
        C --> D[("FAISS index<br/>21 documented chunks")]
    end
    subgraph QUERY["Diagnostic retrieval"]
        E["Technical question"] --> F["Same embedding model"]
        F --> G["Similarity search"]
        G --> H["Top-k passages + source metadata"]
        H --> I["Agent context / cited response"]
    end
    D --> G
```

`sentence-transformers/all-MiniLM-L6-v2` provides semantic embeddings. FAISS searches a persistent index over curated technical references. The documented evaluation uses `top_k=3`. Retrieved passages supply technical context, while deterministic tools supply measured values and numerical calculations.

### Guardrails and uncertainty

The validation workflow checks valid cycle IDs (`0–2204`), actual tool execution, predicted labels, retrieved citations and claims about report generation. It appends deterministic notices for moderate or high prediction uncertainty when required.

Classifier scores are **uncalibrated**. A high score is not a guarantee of correctness. The validation node reduces unsupported claims but is not a comprehensive factual verifier or a guarantee against hallucination.

For example, held-out cycle `972` produces approximately 50.13% weak-leakage and 49.86% severe-leakage scores (top-two margin ≈ 0.27 percentage points), which is reported as high uncertainty rather than a definitive fault-severity assessment.

## Evaluation Results

The following figures are from the repository's documented runs (`seed=42`), not newly reproduced benchmarks. Full precision is retained in the detailed tables.

### Classification performance

| Model | Features | Train CV accuracy | Train CV macro F1 | Held-out accuracy | Held-out macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression (selected)** | **102** | **89.42% ± 4.55** | **85.35% ± 7.00** | **98.25%** | **97.29%** |
| Logistic Regression | 84 | 88.90% ± 6.15 | 85.00% ± 9.27 | 97.37% | 96.41% |
| Random Forest | 102 | 85.60% ± 6.94 | 78.46% ± 10.66 | 94.74% | 92.14% |
| Random Forest | 84 | 85.40% ± 8.72 | 77.48% ± 14.46 | 93.20% | 89.88% |

*CV variability is expressed in percentage points. All four configurations use the same grouped holdout.*

<details>
<summary><strong>Additional held-out metrics</strong></summary>

| Model / features | Macro precision | Macro recall | Brier score | Log loss |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression / 102 | 0.9729 | 0.9729 | 0.0311 | 0.0796 |
| Logistic Regression / 84 | 0.9583 | 0.9704 | 0.0458 | 0.1051 |
| Random Forest / 102 | 0.9245 | 0.9350 | 0.0864 | 0.1529 |
| Random Forest / 84 | 0.9064 | 0.9146 | 0.0859 | 0.1505 |

</details>

### Selected model: class-level performance

| Condition | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| No leakage | 1.0000 | 1.0000 | 1.0000 | 251 |
| Weak leakage | 0.9512 | 0.9512 | 0.9512 | 82 |
| Severe leakage | 0.9675 | 0.9675 | 0.9675 | 123 |
| **Macro average** | **0.9729** | **0.9729** | **0.9729** | **456** |

The selected model correctly classifies 448 of 456 held-out cycles; the eight errors occur between weak and severe leakage. All 251 healthy cycles are correctly classified on this particular holdout.

| Held-out confusion matrices | Feature importances and linear weights |
| :---: | :---: |
| ![Confusion matrices](models/confusion_matrix.png) | ![Feature importance and coefficients](models/feature_importance.png) |

### Residual leakage and cross-regime generalization

| Model / features | Standard block CV F1 | Purged-neighbor CV F1 | Change in F1 | Leave-one-cooler-out F1 |
| --- | ---: | ---: | ---: | ---: |
| Random Forest / 102 | 0.8520 | 0.8318 | −0.0201 | **0.8468** |
| Random Forest / 84 | 0.8472 | 0.8466 | **−0.0006** | 0.5820 |
| Logistic Regression / 102 | 0.9381 | 0.8782 | −0.0599 | 0.6099 |
| Logistic Regression / 84 | 0.9312 | 0.8692 | −0.0621 | 0.5560 |

*These audit experiments use a separate five-fold block-validation protocol; their scores should not be conflated with the four-fold training CV used for model selection. Deltas are as reported (rounding may differ).* 

A naive random five-fold Random Forest baseline reports 0.9949 accuracy and 0.9928 macro F1, illustrating the risk of overly optimistic estimates. Median nearest-neighbor train/test cosine similarity for the 84 physical features decreases from 0.98357 under random splitting to 0.96722 under blockwise splitting.

**Interpretation:** Logistic Regression is the best model under the stated selection protocol, but Random Forest with 102 features performs better on unseen cooler regimes. The small performance difference between 102 and 84 features suggests that physical channels contain substantial predictive information. Neither the purging audit nor the held-out accuracy proves that leakage has been eliminated or that performance transfers to field equipment.

### Agent, retrieval and software tests

| Evaluation | Reported result | Scope |
| --- | ---: | --- |
| Automated tests | **43 passed, 0 failed, 0 skipped** | Unit, integration, live Ollama and Streamlit AppTest; 114.02 s |
| Tool-calling success | **100% (12/12)** | Expected tools selected and executed |
| Response grounding | 91.67% (11/12) | Live agent evaluation |
| Task completion | 91.67% (11/12) | Live agent evaluation |
| Mean agent latency | 52.78 s | Local inference; hardware-dependent |
| RAG Hit@3 | 100% | Five benchmark queries |
| RAG MRR | 0.9000 | Five benchmark queries |
| Mean term coverage | 93.34% | Five benchmark queries |

Results: [agent evaluation JSON](models/agent_eval_results.json) · [evaluation implementation](src/evaluate_agent.py).

<details>
<summary><strong>Observed evaluation failures</strong></summary>

- `Q10_experimental_vs_industrial`: the agent omitted a citation URL from its draft; deterministic validation appended verified citations.
- `Q02_healthy_engineering`: the expected literal substring `eps1` was missing despite the reported engineering computations passing validation.

The small benchmark and string-based checks limit how broadly these results can be interpreted.

</details>

## Dashboard

The Streamlit interface exposes the classifier, raw signals, engineering calculations, agent conversation, tool history and evaluation artifacts. The following are existing application screenshots from the documented local demonstration with Ollama.

### 1 · Cycle diagnosis and sensor visualization

![Cycle diagnosis and multi-rate sensor waveforms for held-out cycle 477](docs/images/cycle_diagnosis.png)

### 2 · Deterministic engineering calculations

![Working-circuit power, thermal analysis and explicit exclusions for cycle 477](docs/images/engineering_calculations.png)

### 3 · Agent chat and tool execution history

![Live Qwen2.5-7B LangGraph diagnostic agent and tool history for cycle 477](docs/images/agent_chat.png)

### 4 · Model comparison and leakage audit

![Model comparison and residual data leakage audit](docs/images/model_evaluation.png)

## Quick Start

### Prerequisites

- Python and Git
- [Ollama](https://ollama.com/) installed and running locally
- Sufficient disk space for the dataset, embedding model and Qwen2.5-7B weights; inference performance depends on RAM, CPU and GPU resources
- Internet access for initial data, dependency and model downloads

### 1. Clone and install

**Windows PowerShell**

```powershell
git clone https://github.com/hetram1/HydroGuard-AI.git
cd HydroGuard-AI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

**Linux / macOS** (equivalent environment setup)

```bash
git clone https://github.com/hetram1/HydroGuard-AI.git
cd HydroGuard-AI
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

### 2. Start the local language model

Ensure the Ollama service is running at `http://localhost:11434` (use `ollama serve` if it is not already running), then execute:

```bash
ollama pull qwen2.5:7b
ollama list
```

Review `.env` for model and context settings. The documented Windows execution uses local Qwen2.5-7B inference. No paid hosted LLM API is required for this workflow.

### 3. Reproduce the data and model artifacts

```bash
python -m src.download_data
python -m src.preprocessing
python -m src.train
python -m src.retrieval --rebuild
```

### 4. Run validation and launch

```bash
pytest -v -rs
python -m src.evaluate_agent
streamlit run app.py
```

Open **[http://localhost:8501](http://localhost:8501)** in your browser. Live LLM tests and agent evaluation require the Ollama service and model to be available.

### Example diagnostic queries

| Task | Example prompt |
| --- | --- |
| Classification | `Predict the pump condition for cycle 1423 and summarize its key sensor measurements.` |
| Physics and boundaries | `For cycle 1746, calculate hydraulic power and volumetric efficiency if possible.` |
| Uncertainty | `Predict the pump condition for cycle 972 and explain how uncertain the model is.` |
| Evidence-based report | `Generate a full diagnostic report for cycle 485.` |
| Input validation | `Diagnose cycle 2500 and retrieve its sensor readings.` (expected: rejection) |

## Repository Structure

```text
HydroGuard-AI/
├── app.py                       # Streamlit application
├── src/
│   ├── download_data.py          # UCI / Zenodo ingestion
│   ├── preprocessing.py          # Feature extraction and grouping
│   ├── train.py                  # Model selection and leakage audits
│   ├── engineering.py            # Deterministic engineering calculations
│   ├── retrieval.py              # Embedding and FAISS retrieval
│   ├── tools.py                  # Six diagnostic tool interfaces
│   ├── agent.py                  # LangGraph workflow and validation
│   └── evaluate_agent.py         # Live diagnostic-agent evaluation
├── data/
│   ├── raw/                      # Downloaded sensor data
│   └── processed/                # Processed features and EDA
├── knowledge_base/               # Curated technical sources
├── models/                       # Model artifacts and evaluation outputs
├── docs/images/                  # Dashboard screenshots
├── tests/                        # Automated test suite
├── .env.example                  # Environment configuration template
├── requirements.txt              # Python dependencies
└── REFERENCES.md                 # Source verification and attribution
```

*Selected project paths; generated artifacts may be created during the reproduction steps.*

## Limitations & Future Work

| Current boundary | Proposed extension (not implemented) |
| --- | --- |
| Reversible test-rig faults rather than progressive field wear | Collect longitudinal industrial pump data across machines and duty cycles |
| Residual similarity and sensitivity to unseen thermal regimes | Machine-level and temporal holdouts, purged validation, domain adaptation and drift monitoring |
| Uncalibrated class scores | Calibration and uncertainty evaluation on independent validation data |
| Summary features discard signal timing | Spectral features and temporal models, evaluated against the existing baseline |
| Missing pump-specific physical parameters | Instrument shaft speed, torque, suction/discharge pressure and case-drain flow |
| Small RAG / agent benchmark and limited response validation | Expand expert-reviewed tests and verify numerical claims against structured tool outputs |
| Local multi-tool inference latency | Optimize retrieval, cache deterministic results and evaluate smaller models |
| Historical cycle-based application | Stream industrial telemetry with human-reviewed maintenance workflows |

For industrial deployment, the classifier and engineering calculations could operate independently of the LLM so that diagnostic availability is not contingent on language-model inference. Any safety-critical decisions would require domain validation and human oversight.

## References

1. Helwig, N., Pignanelli, E., & Schütze, A. (2015). *Condition Monitoring of a Complex Hydraulic System Using Multivariate Statistics.* IEEE I2MTC. [DOI: 10.1109/I2MTC.2015.7151267](https://doi.org/10.1109/I2MTC.2015.7151267).
2. UCI Machine Learning Repository. [*Condition Monitoring of Hydraulic Systems*](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems). [DOI: 10.24432/C5CW21](https://doi.org/10.24432/C5CW21). CC BY 4.0.
3. Khan et al. (2023). *Sensors*. [Full text, PMC10459304](https://pmc.ncbi.nlm.nih.gov/articles/PMC10459304/).
4. Yildirim, Franco-Pereira, & Lillo (2024). *Heliyon*. [Full text, PMC11729634](https://pmc.ncbi.nlm.nih.gov/articles/PMC11729634/).
5. Evolution Motion Solutions. [*Troubleshooting Tips for Hydraulic Systems*](https://www.evolutionmotion.com/data-sheet/troubleshooting-tips-for-hydraulic-systems/). General engineering context.

See [REFERENCES.md](REFERENCES.md) for detailed verification, licenses and attribution of external knowledge sources. The dataset license does not establish the license of the project code.

---

<div align="center">

**HydroGuard AI** · Industrial AI · Physics-Guided Diagnostics · Agentic AI

Developed by [Het Ram](https://github.com/hetram1) · Indian Institute of Technology Patna

</div>
