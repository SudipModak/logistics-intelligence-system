from pathlib import Path

from src.cloud.s3_sync import pull_project_artifacts, sync_project_artifacts


class FakeS3Client:
    def __init__(self):
        self.storage = {}

    def upload_file(self, src_path, bucket, key):
        self.storage[(bucket, key)] = Path(src_path).read_bytes()

    def list_objects_v2(self, Bucket, Prefix):
        keys = [k for (b, k) in self.storage if b == Bucket and k.startswith(Prefix)]
        return {"Contents": [{"Key": k} for k in sorted(keys)]}

    def download_file(self, bucket, key, dst_path):
        Path(dst_path).write_bytes(self.storage[(bucket, key)])


def test_s3_upload_and_pull_roundtrip(tmp_path):
    src_dir = tmp_path / "src_repo"
    (src_dir / "artifacts").mkdir(parents=True)
    (src_dir / "data" / "processed").mkdir(parents=True)
    (src_dir / "reports").mkdir(parents=True)

    (src_dir / "artifacts" / "sla_model.joblib").write_bytes(b"fake-sla")
    (src_dir / "data" / "processed" / "open_cohort.csv").write_text("id\n1\n")
    (src_dir / "reports" / "drift_summary.json").write_text('{"ok": true}')

    fake_s3 = FakeS3Client()
    uploaded = sync_project_artifacts(
        "demo-bucket", base_dir=str(src_dir), s3_client=fake_s3
    )
    assert len(uploaded) == 3

    dst_dir = tmp_path / "ec2_repo"
    downloaded = pull_project_artifacts(
        "demo-bucket", base_dir=str(dst_dir), s3_client=fake_s3
    )
    assert len(downloaded) == 3
    assert (dst_dir / "artifacts" / "sla_model.joblib").read_bytes() == b"fake-sla"
    assert (dst_dir / "reports" / "drift_summary.json").read_text() == '{"ok": true}'
