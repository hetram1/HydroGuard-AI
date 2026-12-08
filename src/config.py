"""Central configuration, dataset metadata, and environment settings for HydroGuard AI."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "knowledge_base"
FAISS_INDEX_DIR = KNOWLEDGE_BASE_DIR / "faiss_index"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

UCI_DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/447/"
    "condition+monitoring+of+hydraulic+systems.zip"
)
ZENODO_FALLBACK_URL = "https://zenodo.org/records/1323611/files/data.zip?download=1"

RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))
NUM_CYCLES = 2205
CYCLE_DURATION_SEC = 60

# LLM and RAG configuration via environment variables
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b").strip()
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "16384"))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.0"))
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "").strip()

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
).strip()
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "4"))


@dataclass(frozen=True)
class SensorSpec:
    """Verified physical sensor specification from official UCI documentation."""

    name: str
    quantity: str
    unit: str
    sampling_hz: int
    circuit: str
    is_virtual: bool = False

    @property
    def samples_per_cycle(self) -> int:
        """Expected number of data points in one 60-second operating cycle."""
        return self.sampling_hz * CYCLE_DURATION_SEC


# Verified against UCI documentation.txt, description.txt, and Yildirim et al. (PMC11729634).
# Only channels explicitly linked in public documentation are tagged to a circuit;
# exact tap locations for PS1, PS3, PS4-PS6, TS1, TS2, VS1 are not itemized in documentation.txt.
SENSOR_SPECS: tuple[SensorSpec, ...] = (
    SensorSpec("PS1", "Pressure", "bar", 100, "unspecified_tap"),
    SensorSpec("PS2", "Pressure", "bar", 100, "primary_documented"),
    SensorSpec("PS3", "Pressure", "bar", 100, "unspecified_tap"),
    SensorSpec("PS4", "Pressure", "bar", 100, "unspecified_tap"),
    SensorSpec("PS5", "Pressure", "bar", 100, "unspecified_tap"),
    SensorSpec("PS6", "Pressure", "bar", 100, "unspecified_tap"),
    SensorSpec("EPS1", "Motor power", "W", 100, "primary_documented"),
    SensorSpec("FS1", "Volume flow", "l/min", 10, "primary_documented"),
    SensorSpec("FS2", "Volume flow", "l/min", 10, "cooler_documented"),
    SensorSpec("TS1", "Temperature", "°C", 1, "unspecified_tap"),
    SensorSpec("TS2", "Temperature", "°C", 1, "unspecified_tap"),
    SensorSpec("TS3", "Temperature", "°C", 1, "cooler_documented"),
    SensorSpec("TS4", "Temperature", "°C", 1, "cooler_documented"),
    SensorSpec("VS1", "Vibration", "mm/s", 1, "unspecified_tap"),
    SensorSpec("CE", "Cooling efficiency (virtual)", "%", 1, "cooler_documented", is_virtual=True),
    SensorSpec("CP", "Cooling power (virtual)", "kW", 1, "cooler_documented", is_virtual=True),
    SensorSpec("SE", "Efficiency factor (virtual)", "%", 1, "primary_documented", is_virtual=True),
)

SENSOR_MAP: dict[str, SensorSpec] = {spec.name: spec for spec in SENSOR_SPECS}
SENSOR_NAMES: list[str] = [spec.name for spec in SENSOR_SPECS]
VIRTUAL_SENSOR_NAMES: tuple[str, ...] = tuple(spec.name for spec in SENSOR_SPECS if spec.is_virtual)
PHYSICAL_SENSOR_NAMES: list[str] = [spec.name for spec in SENSOR_SPECS if not spec.is_virtual]

PROFILE_COLUMNS: list[str] = [
    "cooler_condition",
    "valve_condition",
    "pump_leakage",
    "accumulator_pressure",
    "stable_flag",
]

PUMP_LEAKAGE_LABELS: dict[int, str] = {
    0: "No leakage",
    1: "Weak leakage",
    2: "Severe leakage",
}

STAT_NAMES: tuple[str, ...] = ("mean", "std", "min", "max", "rms", "range")

METADATA_COLUMNS: list[str] = [
    "cycle_id",
    "pump_block_id",
    "joint_block_id",
    *PROFILE_COLUMNS,
    "pump_leakage_label",
]
