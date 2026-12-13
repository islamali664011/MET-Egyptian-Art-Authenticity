# Run in Kaggle after the ZeroGPU Space has already been created.
# No pip installs or package downgrades are performed.
# Paste your Hugging Face WRITE token only in HF_TOKEN.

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

from huggingface_hub import HfApi

if not HF_TOKEN.startswith("hf_") or "PASTE_YOUR" in HF_TOKEN:
    raise ValueError("Paste your Hugging Face WRITE token in HF_TOKEN.")

api = HfApi(token=HF_TOKEN)
account = api.whoami()["name"]

if account != HF_USERNAME:
    raise RuntimeError(
        f"Token belongs to {account}, expected {HF_USERNAME}."
    )

SPACE_ID = f"{HF_USERNAME}/{SPACE_NAME}"

print("=" * 72)
print("THE MET - UPLOAD FILES TO THE EXISTING ZERO-GPU SPACE")
print("=" * 72)
print("Account:", account)
print("Space:", SPACE_ID)

# Confirm the Space already exists. Do not create another one.
info = api.repo_info(
    repo_id=SPACE_ID,
    repo_type="space"
)
print("Existing Space found:", info.id)

workdir = Path(tempfile.mkdtemp(prefix="MET_HF_UPLOAD_"))
clone_dir = workdir / "github_source"

try:
    # Clone only the lightweight public source repository.
    subprocess.run(
        [
            "git", "clone", "--depth", "1",
            GITHUB_REPOSITORY,
            str(clone_dir)
        ],
        check=True
    )

    space_folder = clone_dir / "deploy" / "huggingface_space"

    required = [
        "README.md",
        "app.py",
        "inference_worker.py",
        "requirements.txt"
    ]

    for filename in required:
        path = space_folder / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        print("READY:", filename, path.stat().st_size, "bytes")

    # Validate Hugging Face metadata before sending anything.
    readme_text = (space_folder / "README.md").read_text(
        encoding="utf-8"
    )

    if not readme_text.startswith("---\n"):
        raise RuntimeError("Space README front matter is missing.")

    front_matter = readme_text.split("---", 2)[1]
    short_description_lines = [
        line for line in front_matter.splitlines()
        if line.strip().startswith("short_description:")
    ]

    if len(short_description_lines) != 1:
        raise RuntimeError(
            "README must contain exactly one short_description field."
        )

    description = short_description_lines[0].split(":", 1)[1].strip()
    if len(description) > 60:
        raise RuntimeError(
            f"short_description is {len(description)} characters; max is 60."
        )

    print(
        "README metadata check: PASSED",
        f"({len(description)}/60 characters)"
    )

    # Upload four source files to the existing Space.
    # The YAML error from the earlier attempt is fixed in the current GitHub README.
    print("\nUploading app files...")

    api.upload_folder(
        repo_id=SPACE_ID,
        repo_type="space",
        folder_path=str(space_folder),
        commit_message="Upload MET Egyptian Artifact Inspection application"
    )

    remote_files = set(
        api.list_repo_files(
            repo_id=SPACE_ID,
            repo_type="space"
        )
    )

    missing = sorted(set(required) - remote_files)
    if missing:
        raise RuntimeError(
            "Remote verification failed: " + ", ".join(missing)
        )

    print("\nREMOTE VERIFICATION")
    for filename in required:
        print("VERIFIED:", filename)

    # Report current runtime/hardware without requesting paid resources.
    try:
        runtime = api.get_space_runtime(repo_id=SPACE_ID)
        print("\nSpace stage:", runtime.stage)
        print("Space hardware:", runtime.hardware)
        print("Requested hardware:", runtime.requested_hardware)
    except Exception as exc:
        print("Runtime status can be checked in Space Settings:", str(exc))

    print("\n" + "=" * 72)
    print("UPLOAD COMPLETED")
    print("=" * 72)
    print(
        "Space URL:",
        f"https://huggingface.co/spaces/{SPACE_ID}"
    )
    print("Uploaded source files:", len(required))
    print("No dataset images copied.")
    print("No model retraining.")
    print("No GPU hardware upgrade requested.")

finally:
    HF_TOKEN = None
    del api
    shutil.rmtree(workdir, ignore_errors=True)
