# Upload source files to an ALREADY CREATED Hugging Face ZeroGPU Space.
# Uses plain git; does NOT import or install huggingface_hub.
# Paste the Hugging Face WRITE token only in HF_TOKEN.

HF_TOKEN = "hf_PASTE_YOUR_WRITE_TOKEN_HERE"
HF_USERNAME = "islamali664011"
SPACE_NAME = "met-egyptian-art-inspection"

GITHUB_REPOSITORY = (
    "https://github.com/islamali664011/"
    "MET-Egyptian-Art-Authenticity.git"
)
HF_SPACE_GIT = (
    f"https://huggingface.co/spaces/{HF_USERNAME}/{SPACE_NAME}"
)

import os
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path

if not HF_TOKEN.startswith("hf_") or "PASTE_YOUR" in HF_TOKEN:
    raise ValueError("Paste your Hugging Face WRITE token into HF_TOKEN.")

def run(command, cwd=None, env=None):
    result = subprocess.run(
        command,
        cwd=str(cwd) if cwd else None,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if result.stdout:
        print(result.stdout.rstrip())
    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed ({result.returncode}): {' '.join(command)}"
        )
    return result.stdout

workdir = Path(tempfile.mkdtemp(prefix="MET_HF_GIT_UPLOAD_"))
try:
    # 1. Download only the lightweight application source from GitHub.
    github_dir = workdir / "github_source"
    print("=" * 72)
    print("PHASE 1 - GETTING SPACE SOURCE FROM GITHUB")
    print("=" * 72)

    run([
        "git", "clone", "--depth", "1",
        GITHUB_REPOSITORY,
        str(github_dir)
    ])

    source_dir = github_dir / "deploy" / "huggingface_space"
    required = [
        "README.md",
        "app.py",
        "inference_worker.py",
        "requirements.txt",
    ]

    for name in required:
        p = source_dir / name
        if not p.is_file():
            raise FileNotFoundError(p)
        print("SOURCE READY:", name, p.stat().st_size, "bytes")

    # Validate the Space metadata limit before pushing.
    readme_text = (source_dir / "README.md").read_text(encoding="utf-8")
    if not readme_text.startswith("---\n"):
        raise RuntimeError("Space README front matter is missing.")

    front = readme_text.split("---", 2)[1]
    description_lines = [
        line for line in front.splitlines()
        if line.strip().startswith("short_description:")
    ]
    if len(description_lines) != 1:
        raise RuntimeError("Expected exactly one short_description field.")

    description = description_lines[0].split(":", 1)[1].strip()
    if len(description) > 60:
        raise RuntimeError(
            f"short_description is {len(description)} characters; maximum is 60."
        )
    print("SPACE YAML VALIDATED:", len(description), "/ 60 characters")

    # 2. Create temporary GIT_ASKPASS helper. Token is only in environment.
    askpass = workdir / "git_askpass.sh"
    askpass.write_text(
        '#!/bin/sh\n'
        'case "$1" in\n'
        '  *Username*) printf "%s\\n" "$HF_GIT_USERNAME" ;;\n'
        '  *Password*) printf "%s\\n" "$HF_TOKEN" ;;\n'
        '  *) printf "%s\\n" "$HF_TOKEN" ;;\n'
        'esac\n',
        encoding="utf-8"
    )
    askpass.chmod(
        askpass.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
    )

    env = os.environ.copy()
    env["HF_TOKEN"] = HF_TOKEN
    env["HF_GIT_USERNAME"] = HF_USERNAME
    env["GIT_ASKPASS"] = str(askpass)
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_LFS_SKIP_SMUDGE"] = "1"

    # 3. Clone the existing Space repository. No Space creation call.
    print("\n" + "=" * 72)
    print("PHASE 2 - CLONING EXISTING HUGGING FACE SPACE")
    print("=" * 72)

    space_dir = workdir / "existing_space"
    run([
        "git", "clone",
        HF_SPACE_GIT,
        str(space_dir)
    ], env=env)

    # 4. Copy only the four app source files into the Space clone.
    print("\n" + "=" * 72)
    print("PHASE 3 - STAGING FOUR APPLICATION FILES")
    print("=" * 72)

    for name in required:
        shutil.copy2(source_dir / name, space_dir / name)
        print("STAGED:", name)

    # 5. Commit and push using native git, bypassing broken Hub Python upload.
    run(["git", "config", "user.name", HF_USERNAME], cwd=space_dir)
    run([
        "git", "config", "user.email",
        f"{HF_USERNAME}@users.noreply.huggingface.co"
    ], cwd=space_dir)

    run(["git", "checkout", "-B", "main"], cwd=space_dir)
    run(["git", "add", *required], cwd=space_dir)

    status = run(
        ["git", "status", "--porcelain"],
        cwd=space_dir
    )

    print("\n" + "=" * 72)
    print("PHASE 4 - PUSHING TO EXISTING SPACE")
    print("=" * 72)

    if status.strip():
        run([
            "git", "commit",
            "-m", "Deploy MET Egyptian Artifact Inspection app"
        ], cwd=space_dir)

        run([
            "git", "push", "origin", "HEAD:main"
        ], cwd=space_dir, env=env)
    else:
        print("No changes to push; the Space already has these files.")

    # 6. Verify the four paths exist on the remote main branch.
    print("\n" + "=" * 72)
    print("PHASE 5 - REMOTE GIT VERIFICATION")
    print("=" * 72)

    run(["git", "fetch", "origin", "main"], cwd=space_dir, env=env)

    remote_listing = run([
        "git", "ls-tree", "-r", "--name-only", "FETCH_HEAD"
    ], cwd=space_dir, env=env)

    remote_paths = set(remote_listing.splitlines())
    missing = sorted(set(required) - remote_paths)

    if missing:
        raise RuntimeError(
            "Remote Space is missing: " + ", ".join(missing)
        )

    for name in required:
        print("REMOTE VERIFIED:", name)

    print("\n" + "=" * 72)
    print("HUGGING FACE SPACE SOURCE UPLOAD COMPLETED")
    print("=" * 72)
    print("Space URL:")
    print(f"https://huggingface.co/spaces/{HF_USERNAME}/{SPACE_NAME}")
    print("Upload method: native git push")
    print("huggingface_hub Python upload API: NOT USED")
    print("Space recreated: NO")
    print("Hardware changed: NO")
    print("Museum dataset uploaded: NO")
    print("Model retraining: NO")

finally:
    HF_TOKEN = None
    os.environ.pop("HF_TOKEN", None)
    os.environ.pop("HF_GIT_USERNAME", None)
    shutil.rmtree(workdir, ignore_errors=True)
    print("\nTemporary upload files removed.")
