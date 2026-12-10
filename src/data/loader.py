from pathlib import Path
from src.utils.logger import get_logger
import pandas as pd
import yaml

logger=get_logger(__name__)
DATE_COLUMNS: dict[str, list[tuple[str, str]]] = {
    "orders": [("order_datetime", "order_datetime")],
    "shipment": [("shipment_date", "shipment_datetime")],
    "outcomes": [
        ("delivery_datetime", "delivery_datetime"),
        ("rto_datetime", "rto_datetime"),
        ("outcomes_recorded_at", "outcomes_recorded_at"),
    ],
}


def load_config(config_path="configs/config.yaml"):
    """Load configuration from YAML file."""
    path = Path(config_path)
    if not path.exists():
        logger.error(f"config file not found: {path.resolve()}")
        raise FileNotFoundError(f"Config file not found: {path.resolve()}")
    with path.open("r", encoding="utf-8") as f:
        logger.info(f"loaded config from {path}")
        return yaml.safe_load(f)


def load_raw_tables(config, base_dir="."):
    """Load CSV tables from config and parse dates."""
    raw_dir = Path(base_dir) / config["data"]["raw_dir"]
    dt_format = config["dates"]["datetime_format"]
    tables: dict[str, pd.DataFrame] = {}

    for name, filename in config["data"]["files"].items():
        file_path = raw_dir / filename
        if not file_path.exists():
            logger.error(f"Missing raw data file:  {file_path.resolve()}")
            raise FileNotFoundError(f"Missing raw data file: {file_path.resolve()}")

        df = pd.read_csv(file_path)
        for src_col, dst_col in DATE_COLUMNS.get(name, []):
            df[dst_col] = pd.to_datetime(df[src_col], format=dt_format, errors="coerce")
        tables[name] = df
        logger.info(f"Loaded '{name}': {len(df):,} rows, {df.shape[1]} cols")
    return tables
