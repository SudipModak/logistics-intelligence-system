from pathlib import Path

import boto3

from src.utils.logger import get_logger

logger = get_logger(__name__)

ARTIFACT_PATTERNS = [
    ("artifacts", "*.joblib"),
    ("data/processed", "*.csv"),
    ("reports", "drift_summary.json"),
]


def _get_client(s3_client=None):
    """Return injected S3 client (for tests) or real boto3 S3 client."""
    return s3_client if s3_client is not None else boto3.client("s3")


def sync_project_artifacts(
    bucket: str,
    prefix: str = "logistics-intelligence",
    base_dir: str = ".",
    s3_client=None,
) -> list[str]:
    """Upload trained models, processed cohorts, and drift summary to S3."""
    client = _get_client(s3_client)
    root = Path(base_dir)
    uploaded_keys = []

    for folder, pattern in ARTIFACT_PATTERNS:
        target_dir = root / folder
        if not target_dir.exists():
            continue
        for file_path in sorted(target_dir.glob(pattern)):
            rel_posix = file_path.relative_to(root).as_posix()
            s3_key = f"{prefix}/{rel_posix}"
            client.upload_file(str(file_path), bucket, s3_key)
            uploaded_keys.append(s3_key)
            logger.info(f"Uploaded s3://{bucket}/{s3_key}")

    return uploaded_keys


def pull_project_artifacts(
    bucket: str,
    prefix: str = "logistics-intelligence",
    base_dir: str = ".",
    s3_client=None,
) -> list[str]:
    """Download models and data from S3 prefix into local workspace."""
    client = _get_client(s3_client)
    root = Path(base_dir)
    downloaded = []

    response = client.list_objects_v2(Bucket=bucket, Prefix=f"{prefix}/")
    for obj in response.get("Contents", []):
        s3_key = obj["Key"]
        rel_path = s3_key.removeprefix(f"{prefix}/")
        if not rel_path:
            continue
        local_path = root / rel_path
        local_path.parent.mkdir(parents=True, exist_ok=True)
        client.download_file(bucket, s3_key, str(local_path))
        downloaded.append(str(local_path))
        logger.info(f"Downloaded s3://{bucket}/{s3_key} -> {local_path}")

    return downloaded
