# Run this file as one Kaggle cell or with: python upload_space_from_kaggle.py
# Enter the Hugging Face WRITE token only in this Kaggle session.
# This script creates a FREE ZERO-GPU Space (no CPU Basic / PRO requirement).

HF_TOKEN = "hf_PASTE_YOUR_WRITE_TOKEN_HERE"
HF_USERNAME = "islamali664011"
SPACE_NAME = "met-egyptian-art-inspection"
SPACE_HARDWARE = "zero-a10g"

GITHUB_REPOSITORY = (
    "https://github.com/islamali664011/"
    "MET-Egyptian-Art-Authenticity.git"
)

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# Do not downgrade huggingface_hub here.
# The older <1.0 constraint caused the Kaggle dependency conflicts previously.
try:
    import huggingface_hub
    from huggingface_hub import HfApi
except ImportError as exc:
    raise RuntimeError(
        "huggingface_hub is missing. Install a current compatible version "
        "with: pip install -U 'huggingface_hub>=1.32,<2'"
    ) from exc

if not HF_TOKEN.startswith("hf_") or "PASTE_YOUR" in HF_TOKEN:
    raise ValueError("Paste your Hugging Face WRITE token into HF_TOKEN.")

api = HfApi(token=HF_TOKEN)
account = api.whoami()
account_name = account.get("name")

if account_name != HF_USERNAME:
    raise RuntimeError(
        f"Token account is '{account_name}', but HF_USERNAME is '{HF_USERNAME}'."
    )

space_id = f"{HF_USERNAME}/{SPACE_NAME}"
work_dir = Path(tempfile.mkdtemp(prefix="met_hf_zerogpu_"))

print("=" * 72)
print("THE MET - CREATE FREE HUGGING FACE ZERO-GPU SPACE")
print("=" * 72)
print("Authenticated account:", account_name)
print("Hugging Face Hub library:", huggingface_hub.__version__)
print("Target Space:", space_id)
print("Requested hardware:", SPACE_HARDWARE)

clone_dir = work_dir / "github_source"

subprocess.run(
    ["git", "clone", "--depth", "1", GITHUB_REPOSITORY, str(clone_dir)],
    check=True
)

space_folder = clone_dir / "deploy" / "huggingface_space"

required_files = [
    "README.md",
    "app.py",
    "inference_worker.py",
    "requirements.txt",
]

for filename in required_files:
    path = space_folder / filename
    if not path.is_file():
        raise FileNotFoundError(path)
    print("READY:", filename, path.stat().st_size, "bytes")

# Explicitly create the Space on ZeroGPU.
# Do not omit space_hardware: that would request CPU Basic and can return HTTP 402.
try:
    space_url = api.create_repo(
        repo_id=space_id,
        repo_type="space",
        space_sdk="gradio",
        space_hardware=SPACE_HARDWARE,
        private=False,
        exist_ok=True,
    )
except Exception as exc:
    shutil.rmtree(work_dir, ignore_errors=True)
    message = str(exc)
    raise RuntimeError(
        "ZeroGPU Space creation was rejected. No CPU Basic fallback was attempted.\n"
        "Check that the Hugging Face account is verified, older than 30 days, "
        "in good standing, and has not exceeded the free two-Space limit.\n"
        "Original error: " + message
    ) from exc

print("Space repository:", space_url)

# If the Space already existed, explicitly request ZeroGPU as well.
try:
    runtime = api.get_space_runtime(repo_id=space_id)
    if getattr(runtime, "hardware", None) != SPACE_HARDWARE:
        runtime = api.request_space_hardware(
            repo_id=space_id,
            hardware=SPACE_HARDWARE,
        )
    print("Requested ZeroGPU hardware:", SPACE_HARDWARE)
except Exception as exc:
    raise RuntimeError(
        "The Space repository exists, but ZeroGPU hardware could not be set. "
        "Check the account's ZeroGPU eligibility and free-space limit. "
        + str(exc)
    ) from exc

api.upload_folder(
    repo_id=space_id,
    repo_type="space",
    folder_path=str(space_folder),
    commit_message="Deploy MET Egyptian Artifact Inspection on ZeroGPU",
)

remote_files = set(
    api.list_repo_files(repo_id=space_id, repo_type="space")
)
missing = sorted(set(required_files) - remote_files)
if missing:
    raise RuntimeError("Remote verification failed: " + ", ".join(missing))

print("\nREMOTE VERIFICATION")
for filename in required_files:
    print("VERIFIED:", filename)

try:
    runtime = api.get_space_runtime(repo_id=space_id)
    print("\nSpace stage:", runtime.stage)
    print("Space hardware:", runtime.hardware)
    print("Requested hardware:", runtime.requested_hardware)
except Exception as exc:
    print("Runtime status will be visible in Space Settings:", str(exc))

HF_TOKEN = None
del api
shutil.rmtree(work_dir, ignore_errors=True)

print("\n" + "=" * 72)
print("THE MET - ZERO-GPU SPACE SOURCE UPLOAD COMPLETED")
print("=" * 72)
print("Space URL:", f"https://huggingface.co/spaces/{space_id}")
print("Hardware requested:", SPACE_HARDWARE)
print("GPU billing:", "FREE SHARED ZERO-GPU QUOTA")
print("Uploaded files:", len(required_files))
print("No museum image dataset uploaded.")
print("No 14.89 GB archive copied.")
print("No source model weights copied.")
print("=" * 72)
