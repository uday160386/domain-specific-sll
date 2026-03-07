#!/usr/bin/env python3
"""
Clone GitHub repositories and convert their contents to .txt files.
Each repo gets its own output folder containing one .txt per source file.
"""

import os
import subprocess
import shutil
import sys
from pathlib import Path

# ── Configuration ─────────────────────────────────────────────────────────────

GITHUB_URLS = [
    "https://github.com/spring-projects/spring-petclinic",
"https://github.com/spring-projects/spring-boot",
"https://github.com/eugenp/tutorials",
"https://github.com/gothinkster/spring-boot-realworld-example-app",
"https://github.com/jhipster/jhipster-sample-app",
"https://github.com/codecentric/spring-boot-admin",
"https://github.com/cucumber/cucumber-jvm",
"https://github.com/serenity-bdd/serenity-cucumber-starter",
"https://github.com/cucumber/cucumber-java-skeleton",
"https://github.com/appium/appium-xcuitest-driver",
"https://github.com/SeleniumHQ/selenium",
"https://github.com/spring-projects/spring-framework",
"https://github.com/apache/commons-lang",
"https://github.com/google/guava",
"https://github.com/mockito/mockito",
"https://github.com/assertj/assertj-core",
"https://github.com/pytest-dev/pytest",
"https://github.com/pallets/flask",
"https://github.com/topics/fintech",
"https://github.com/topics/banking",
"https://github.com/finos/legend",
"https://github.com/OpenBankingUK/read-write-api-specs",
"https://github.com/openmf/mifos-mobile",
"https://github.com/actions/starter-workflows",
"https://github.com/marketplace?type=actions",
"https://github.com/jenkinsci/pipeline-examples",
"https://github.com/gitlabhq/gitlab-recipes",
"https://github.com/MicrosoftDocs/azure-devops-yaml-schema",
"https://github.com/tiangolo/fastapi",
"https://github.com/pallets/flask",
"https://github.com/pandas-dev/pandas",
"https://github.com/scikit-learn/scikit-learn",
"https://github.com/pydantic/pydantic",
"https://github.com/topics/fintech",
"https://github.com/dastergon/awesome-sre",
"https://github.com/resilience4j/resilience4j",
"https://github.com/launchdarkly/java-server-sdk",
"https://github.com/Unleash/unleash",
"https://github.com/open-telemetry/opentelemetry-java",
"https://github.com/terraform-aws-modules/",
"https://github.com/Azure/azure-quickstart-templates",
"https://github.com/aws-samples/",
"https://github.com/Azure-Samples/",
"https://github.com/gruntwork-io/terragrunt-infrastructure-modules",
"https://github.com/cloudposse/",
"https://github.com/spring-projects/spring-security",
"https://github.com/OWASP/CheatSheetSeries",
"https://github.com/OWASP/wstg",
"https://github.com/hashicorp/vault",
"https://github.com/jwtk/jjwt",
"https://github.com/jhipster/jhipster-sample-app",
"https://github.com/OWASP/owasp-mstg",
"https://github.com/langchain-ai/langchain",
"https://github.com/microsoft/autogen",
"https://github.com/joaomdmoura/crewAI",
"https://github.com/run-llama/llama_index",
"https://github.com/langchain-ai/langchain",
"https://github.com/openai/openai-cookbook",
"https://github.com/BerriAI/litellm",
"https://github.com/mockito/mockito",
"https://github.com/wiremock/wiremock",
"https://github.com/testcontainers/testcontainers-java",
"https://github.com/pytest-dev/pytest-mock",
"https://github.com/jamielennox/responses",
"https://github.com/encode/httpx"
]

# Root directory where clones and outputs are stored
WORK_DIR = Path("data/txt/")
CLONES_DIR = WORK_DIR / "clones"
OUTPUT_DIR = WORK_DIR / "txt_output"

# File extensions to convert (add/remove as needed)
TEXT_EXTENSIONS = {
    ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".kt", ".scala",
    ".c", ".cpp", ".h", ".hpp", ".cs", ".go", ".rs", ".rb", ".php",
    ".swift", ".m", ".sh", ".bash", ".zsh", ".ps1",
    ".html", ".htm", ".xml", ".json", ".yaml", ".yml", ".toml", ".ini",
    ".cfg", ".conf", ".env", ".properties",
    ".md", ".markdown", ".rst", ".txt", ".csv", ".sql",
    ".tf", ".tfvars", ".hcl",
    ".dockerfile", "", # also match files named "Dockerfile", "Makefile", etc.
}

# Filenames with no extension to include
INCLUDE_FILENAMES = {
    "Dockerfile", "Makefile", "Jenkinsfile", "Vagrantfile",
    "README", "LICENSE", "CHANGELOG", ".gitignore", ".env.example",
}

# Directories to skip entirely
SKIP_DIRS = {
    ".git", "node_modules", "__pycache__", ".gradle", ".mvn",
    "build", "dist", "target", ".idea", ".vscode", "vendor",
}

MAX_FILE_SIZE_MB = 2  # Skip files larger than this

# ── Helpers ───────────────────────────────────────────────────────────────────

def log(msg: str) -> None:
    print(msg, flush=True)


def clone_repo(url: str, dest: Path) -> bool:
    """Shallow-clone a repo. Returns True on success."""
    if dest.exists():
        log(f"  [skip clone] {dest.name} already exists")
        return True
    log(f"  Cloning {url} → {dest.name} ...")
    result = subprocess.run(
        ["git", "clone", "--depth", "1", url, str(dest)],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        log(f"  [ERROR] Clone failed: {result.stderr.strip()}")
        return False
    log(f"  ✓ Cloned {dest.name}")
    return True


def should_include(path: Path) -> bool:
    """Return True if this file should be converted to .txt."""
    if path.stat().st_size > MAX_FILE_SIZE_MB * 1024 * 1024:
        return False
    suffix = path.suffix.lower()
    if suffix in TEXT_EXTENSIONS:
        return True
    if path.name in INCLUDE_FILENAMES:
        return True
    return False


def safe_read(path: Path) -> str | None:
    """Try UTF-8 then latin-1; return None if binary/unreadable."""
    for enc in ("utf-8", "latin-1"):
        try:
            return path.read_text(encoding=enc)
        except (UnicodeDecodeError, PermissionError):
            continue
    return None


def convert_repo(clone_dir: Path, out_dir: Path) -> tuple[int, int]:
    """
    Walk a cloned repo and write each eligible file as a .txt.
    Returns (converted, skipped) counts.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    converted = skipped = 0

    for src in clone_dir.rglob("*"):
        # Skip unwanted directories
        if any(skip in src.parts for skip in SKIP_DIRS):
            continue
        if not src.is_file():
            continue
        if not should_include(src):
            skipped += 1
            continue

        content = safe_read(src)
        if content is None:
            skipped += 1
            continue

        # Mirror the directory structure inside out_dir
        rel = src.relative_to(clone_dir)
        txt_path = out_dir / rel.parent / (rel.name + ".txt")
        txt_path.parent.mkdir(parents=True, exist_ok=True)

        header = (
            f"# Source: {src.relative_to(clone_dir)}\n"
            f"# Repo:   {clone_dir.name}\n"
            f"{'=' * 72}\n\n"
        )
        txt_path.write_text(header + content, encoding="utf-8")
        converted += 1

    return converted, skipped


def repo_name_from_url(url: str) -> str:
    """Extract 'owner__repo' slug from a GitHub URL."""
    parts = url.rstrip("/").split("/")
    return f"{parts[-2]}__{parts[-1]}"


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    CLONES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total_converted = total_skipped = 0
    success_repos = []
    failed_repos = []

    for url in GITHUB_URLS:
        slug = repo_name_from_url(url)
        log(f"\n{'─' * 60}")
        log(f"Repo: {slug}")

        clone_dest = CLONES_DIR / slug
        ok = clone_repo(url, clone_dest)
        if not ok:
            failed_repos.append(url)
            continue

        out_dest = OUTPUT_DIR / slug
        log(f"  Converting files → {out_dest} ...")
        converted, skipped = convert_repo(clone_dest, out_dest)
        log(f"  ✓ {converted} files converted, {skipped} skipped")

        total_converted += converted
        total_skipped += skipped
        success_repos.append(slug)

    log(f"\n{'=' * 60}")
    log(f"Done!")
    log(f"  Repos processed : {len(success_repos)}")
    log(f"  Repos failed    : {len(failed_repos)}")
    log(f"  Files converted : {total_converted}")
    log(f"  Files skipped   : {total_skipped}")
    log(f"  Output directory: {OUTPUT_DIR.resolve()}")

    if failed_repos:
        log("\nFailed repos:")
        for r in failed_repos:
            log(f"  • {r}")


if __name__ == "__main__":
    # Quick dependency check
    if shutil.which("git") is None:
        sys.exit("ERROR: 'git' is not installed or not on PATH.")
    main()
