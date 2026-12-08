# References and Source Verification

All datasets, scientific papers, engineering references, and software documentation used in HydroGuard AI were verified for relevance, accessibility, and license/reuse terms.

## 1. Primary Dataset

- **Condition Monitoring of Hydraulic Systems** (UCI Machine Learning Repository, Dataset ID 447)  
  - Creators: Nikolai Helwig, Eliseo Pignanelli, Andreas Schütze (ZeMA gGmbH / Saarland University)  
  - Official URL: https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems  
  - Direct Archive: https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip  
  - Alternative Mirror (Zenodo): https://zenodo.org/records/1323611  
  - DOI: https://doi.org/10.24432/C5CW21  
  - License: CC BY 4.0  
  - Verified files: `documentation.txt`, `description.txt`, `profile.txt`, and 17 raw sensor matrices (`PS1–PS6`, `EPS1`, `FS1–FS2`, `TS1–TS4`, `VS1`, `CE`, `CP`, `SE`).

## 2. Scientific and Engineering Literature

- **Helwig, N., Pignanelli, E., & Schütze, A. (2015).** *Condition Monitoring of a Complex Hydraulic System Using Multivariate Statistics.* Proc. IEEE International Instrumentation and Measurement Technology Conference (I2MTC 2015), Pisa, Italy, May 11–14, 2015, pp. 210–215.  
  - DOI: https://doi.org/10.1109/I2MTC.2015.7151267  
  - Access note: IEEE Xplore metadata/paywall; experimental details cross-verified via official UCI documentation and open-access derivatives below.

- **Khan, H. A., Bhatti, U., Kamal, K., Alkahtani, M., Abidi, M. H., & Mathavan, S. (2023).** *Fault Classification for Cooling System of Hydraulic Machinery Using AI.* Sensors, 23(16), 7115.  
  - URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC10459304/  
  - License: Creative Commons Attribution (CC BY 4.0)  
  - Verification: Accessed and parsed (`200 OK`); used for test-rig multi-fault overview and evaluation context.

- **Yildirim, C., Franco-Pereira, A. M., & Lillo, R. E. (2024/2025).** *Condition monitoring and multi-fault classification of hydraulic systems using multivariate functional data analysis.* Heliyon, 11(1).  
  - URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC11729634/  
  - License: Creative Commons Attribution-NonCommercial (CC BY-NC 4.0)  
  - Verification: Accessed and parsed (`200 OK`); used for verified component naming (`MP1`, `V10`, `A1–A4`, `SP1`, `C1`), circuit breakdown, and virtual sensor dependencies (`CE`, `CP`, `SE`). Appropriate for academic non-commercial use with attribution.

- **Evolution Motion Solutions (Womack Group, LLC).** *Troubleshooting Tips for Hydraulic Systems (Design Data Sheet 63).*  
  - URL: https://www.evolutionmotion.com/data-sheet/troubleshooting-tips-for-hydraulic-systems/  
  - License / Reuse: Copyright © 2026 Womack Group, LLC DBA Evolution Motion Solutions (all rights reserved).  
  - Verification: Accessed (`200 OK`). Content was **not** copied verbatim due to proprietary copyright; referenced conceptually only as general field troubleshooting context, explicitly distinguished from equipment-specific OEM manuals.

## 3. Framework Documentation

- **LangChain Tools Documentation**: https://docs.langchain.com/oss/python/langchain/tools (`200 OK`)
- **LangChain ChatOllama Integration**: https://docs.langchain.com/oss/python/integrations/chat/ollama (`200 OK`)
- **LangGraph Workflows and Agents**: https://docs.langchain.com/oss/python/langgraph/workflows-agents (`200 OK`)
- **LangGraph Interrupts**: https://docs.langchain.com/oss/python/langgraph/interrupts (`200 OK`)
- **Ollama Qwen2.5 7B Library**: https://ollama.com/library/qwen2.5:7b
- **Sentence-Transformers all-MiniLM-L6-v2**: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2

## 4. Reference GitHub Implementations Reviewed

All four repositories were inspected via the GitHub API for architectural ideas and pitfalls; no source code was copied verbatim from unlicensed repositories:

1. **JonMuel/hydraulic-condition-monitoring** (MIT License) — https://github.com/JonMuel/hydraulic-condition-monitoring  
   - Key insight adopted: Demonstrated that naive random cycle-wise train/test splitting leaks near-identical neighboring cycles across splits, and implemented blockwise `StratifiedGroupKFold` evaluation to expose true generalization performance.
2. **elahi-me-kuet/hydraulic-system-condition-monitoring** (No license specified) — https://github.com/elahi-me-kuet/hydraulic-system-condition-monitoring  
   - Reviewed for multi-sensor statistical feature framing (`mean`, `std`, `min`, `max`, `rms`, `range`) on internal pump leakage; avoided its random 75/25 split to prevent temporal data leakage.
3. **sneha2003/machineguard-ai** (MIT License) — https://github.com/sneha2003/machineguard-ai  
   - Reviewed for portfolio-grade condition-monitoring UX framing and explicit separation of test-rig cycle IDs from fleet equipment claims.
4. **SatvikSPandey/industrial-maintenance-agent** (No license specified) — https://github.com/SatvikSPandey/industrial-maintenance-agent  
   - Reviewed for LangGraph + FAISS + Streamlit integration patterns; intentionally avoided its 6-agent architecture in favor of a focused single-agent multi-tool LangGraph workflow as required.
