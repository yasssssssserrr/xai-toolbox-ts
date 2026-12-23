# /// script
# dependencies = ["boto3[crt]>=1.45"]
# ///
"""Zip the site and deploy it to AWS Amplify, replacing the online demo.

Makes the same three calls as `aws amplifygen3 deploy --prebuilt`, but that command stops an upload after a fixed
time, which a home connection can miss. Here an upload may take as long as it needs while data keeps moving.
Uses your normal AWS sign-in.
usage: uv run --no-project deploy.py
"""
import base64
import hashlib
import sys
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from make_deploy_zip import HERE, build_zip

APP = {"AppName": "xai-toolbox", "EnvironmentName": "production"}
SITE = "https://xai-toolbox.amplify.app"
STALL_S, DEPLOY_WAIT_S = 120, 600  # give up when no data moves for STALL_S; the link itself is valid for an hour


def upload(client, archive: Path) -> str:
    """Send the zip to Amplify and return its upload id. Nothing is online yet after this."""
    with open(archive, "rb") as f:
        digest = base64.b64encode(hashlib.file_digest(f, "sha256").digest()).decode()
        up = client.create_source_upload(ZipUpload={"Digest": digest})
        f.seek(0)
        headers = {"Content-Type": "application/zip", "Content-Length": str(archive.stat().st_size), "x-amz-checksum-sha256": digest}
        request = urllib.request.Request(up["ZipUpload"]["UploadUrl"], data=f, headers=headers, method="PUT")
        with urllib.request.urlopen(request, timeout=STALL_S):  # raises on any HTTP error
            return up["SourceUploadId"]


def release(client, upload_id: str, poll_s: float = 2) -> dict:
    """Put an uploaded zip online and wait; stops with an error unless the deployment succeeded."""
    source = {"ManualUploadSource": {"SourceUploadId": upload_id, "SourceType": "PREBUILT_ARTIFACT"}}
    deployment = client.create_deployment(**APP, SourceConfig=source)["DeploymentId"]
    end = time.monotonic() + DEPLOY_WAIT_S
    while True:
        d = client.get_deployment(**APP, DeploymentId=deployment)
        if d["Status"] == "SUCCEEDED":
            return d
        if d["Status"] not in ("QUEUED", "IN_PROGRESS") or time.monotonic() > end:
            sys.exit(f"deployment {deployment} did not succeed: {d['Status']}")
        time.sleep(poll_s)


def stale(archive: Path, site: str = SITE) -> list[str]:
    """Files the site does not serve as they are in the zip. The CDN keeps one copy per compression and ignores ?v=."""
    def differs(job: tuple[str, str, str]) -> bool:
        name, md5, encoding = job
        request = urllib.request.Request(f"{site}/{name}", headers={"Accept-Encoding": encoding}, method="HEAD")
        try:
            with urllib.request.urlopen(request, timeout=30) as r:
                return md5 not in r.headers.get("ETag", "")  # Amplify's ETag is the file's MD5
        except urllib.error.URLError:
            return True

    with zipfile.ZipFile(archive) as z:
        jobs = [(n, hashlib.md5(z.read(n)).hexdigest(), e) for n in z.namelist() for e in ("br", "gzip")]
    with ThreadPoolExecutor(16) as pool:
        return sorted({job[0] for job, bad in zip(jobs, pool.map(differs, jobs)) if bad})


def main() -> None:
    import boto3

    client = boto3.client("amplifygen3")
    client.get_app(AppName=APP["AppName"])  # a sign-in problem shows up before the long part
    archive = HERE / "veriscope_deploy.zip"
    print(f"{build_zip(archive)} files, {archive.stat().st_size / 1e6:.1f} MB. Uploading...", flush=True)
    upload_id = upload(client, archive)
    print("Uploaded. Deploying...", flush=True)
    print(f"Online: {release(client, upload_id)['DomainName']}", flush=True)
    if old := stale(archive):
        sys.exit(f"{SITE} still serves an old copy of {len(old)} files, such as {old[:3]}")
    print(f"{SITE} serves every file of this version.")


if __name__ == "__main__":
    main()
