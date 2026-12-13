# Run this file as one Kaggle cell or with: python upload_space_from_kaggle.py
# The Hugging Face token is entered only in this file/session, never committed.

HF_TOKEN = "hf_PASTE_YOUR_WRITE_TOKEN_HERE"
HF_USERNAME = "islamali664011"
SPACE_NAME = "met-egyptian-art-inspection"

GITHUB_REPOSITORY = (
    "https://github.com/islamali664011/"
    "MET-Egyptian-Art-Authenticity.git"
)

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

if not HF_TOKEN.startswith("hf_") or "PASTE_YOUR" in HF_TOKEN:
    raise ValueError("Paste your Hugging Face write token into HF_TOKEN.")

try:
    import huggingface_hub
    from huggingface_hub import HfApi
except ImportError:
    subprocess.check_call([
        os.sys.executable, "-m", "pip", "install",
        "huggingface_hub>=0.26,<1.0"
    ])
    from huggingface_hub import HfApi

api = HfApi(token=HF_TOKEN)
who = api.whoami()
authenticated_user = who.get("name")

if authenticated_user != HF_USERNAME:
    raise RuntimeError(
        f"Token belongs to '{authenticated_user}', but HF_USERNAME is "
        f"'{HF_USERNAME}'. Change HF_USERNAME to the account returned by whoami()."
    )

space_id = f"{HF_USERNAME}/{SPACE_NAME}"
work_dir = Path(tempfile.mkdtemp(prefix="met_hf_space_"))

print("=" * 72)
print("THE MET - CREATE AND UPLOAD HUGGING FACE SPACE")
print("=" * 72)
print("Authenticated Hugging Face account:", authenticated_user)
print("Target Space:", space_id)

# Download only the small source repository; no images or 14.89 GB archive.
clone_dir = work_dir / "github_source"

subprocess.run(
    [
        "git", "clone", "--depth", "1",
        GITHUB_REPOSITORY,
        str(clone_dir)
    ],
    check=True
)

space_folder = clone_dir / "deploy" / "huggingface_space"

required_files = [
    "README.md",
    "app.py",
    "inference_worker.py",
    "requirements.txt"
]

for name in required_files:
    file_path = space_folder / name
    if not file_path.is_file():
        raise FileNotFoundError(f"Deployment file missing: {file_path}")
    print("READY:", name, f"{file_path.stat().st_size:,} bytes")

# Create the Space if it does not already exist.
created_url = api.create_repo(
    repo_id=space_id,
    repo_type="space",
    space_sdk="gradio",
    private=False,
    exist_ok=True
)

print("\nSpace repository:", created_url)

# Upload exactly the four deployment files.
api.upload_folder(
    repo_id=space_id,
    repo_type="space",
    folder_path=str(space_folder),
    commit_message="Deploy MET Egyptian Artifact Inspection Gradio app"
)

# Verify the remote files.
remote_files = set(
    api.list_repo_files(repo_id=space_id, repo_type="space")
)

missing_remote = sorted(set(required_files) - remote_files)

if missing_remote:
    raise RuntimeError(
        "Space upload verification failed: " + ", ".join(missing_remote)
    )

print("\nREMOTE VERIFICATION")
for name in required_files:
    print("VERIFIED:", name)

space_url = f"https://huggingface.co/spaces/{space_id}"

print("\n" + "=" * 72)
print("SPACE CODE UPLOAD COMPLETED")
print("=" * 72)
print("Space:", space_url)
print("Files uploaded:", len(required_files))
print("No dataset images uploaded.")
print("No model checkpoints copied into the Space repository.")
print("PatchCore assets are downloaded from the public GitHub Release at app startup.")
print("DINOv2 and BiRefNet-HR pretrained weights are downloaded from their official sources.")

# Clear token from the live Python namespace after upload.
HF_TOKEN = None
del api

shutil.rmtree(work_dir, ignore_errors=True)

print("\nNEXT: Open Space Settings -> Hardware and choose NVIDIA T4 Small.")
