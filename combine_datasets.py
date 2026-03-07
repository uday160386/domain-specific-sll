"""
combine_datasets.py — Merge and weight all domain training files
into a single combined_domain.txt ready for training.

Usage:
    python combine_datasets.py
    python combine_datasets.py --output data/my_combined.txt

Domains supported:
    springboot, bdd_tests, unit_tests, finance, cicd,
    python, prod_deployments, cloud, security, agentic_ai
"""

import os
import re
import argparse


DOMAIN_FILES = {
    "springboot":       "data/springboot.txt",
    "bdd_tests":        "data/bdd_tests.txt",
    "unit_tests":       "data/unit_tests.txt",
    "finance":          "data/finance.txt",
    "cicd":             "data/cicd.txt",
    "python":           "data/python.txt",
    "prod_deployments": "data/prod_deployments.txt",
    "cloud":            "data/cloud.txt",
    "security":         "data/security.txt",
    "agentic_ai":       "data/agentic_ai.txt",
}

# Finance and security get extra weight for banking/finance model quality
DOMAIN_WEIGHTS = {
    "finance":          3,
    "security":         2,
    "springboot":       2,
    "prod_deployments": 2,
    "bdd_tests":        1,
    "unit_tests":       1,
    "cicd":             1,
    "python":           1,
    "cloud":            1,
    "agentic_ai":       1,
}


def clean_text(text: str) -> str:
    """Basic cleaning for training data."""
    text = re.sub(r'\r\n', '\n', text)          # normalize line endings
    text = re.sub(r'\r', '\n', text)             # handle old-style CR
    text = re.sub(r'\n{4,}', '\n\n\n', text)    # collapse excessive blank lines
    text = re.sub(r'[ \t]+\n', '\n', text)      # remove trailing whitespace
    text = re.sub(r'\x00', '', text)             # remove null bytes
    return text.strip()


def main():
    parser = argparse.ArgumentParser(description="Combine domain datasets for SLM training")
    parser.add_argument("--output", type=str, default="data/combined_domain.txt",
                        help="Output file path (default: data/combined_domain.txt)")
    parser.add_argument("--no-weights", action="store_true",
                        help="Use equal weights for all domains (no repetition)")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    combined = []
    total_chars = 0
    skipped = []

    print("\n" + "=" * 60)
    print("  Domain SLM — Dataset Combiner")
    print("=" * 60 + "\n")

    for domain, filepath in DOMAIN_FILES.items():
        if not os.path.exists(filepath):
            skipped.append(domain)
            print(f"  [SKIP] {domain:20s} — file not found: {filepath}")
            continue

        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()

        text = clean_text(text)
        weight = 1 if args.no_weights else DOMAIN_WEIGHTS.get(domain, 1)
        combined.extend([text] * weight)
        total_chars += len(text) * weight

        print(f"  [OK]   {domain:20s} — {len(text):>12,} chars  (weight={weight}x  →  {len(text)*weight:,} effective)")

    if not combined:
        print("\n❌ No domain files found. Please add .txt files to the data/ directory.")
        print("   See README.md for instructions on how to prepare each domain.\n")
        return

    full_text = "\n\n\n".join(combined)

    with open(args.output, "w", encoding="utf-8") as f:
        f.write(full_text)

    print(f"\n{'─' * 60}")
    print(f"  ✅ Combined dataset written to: {args.output}")
    print(f"     Total characters : {len(full_text):,}")
    print(f"     Approximate tokens: {len(full_text) // 4:,}  (rough estimate)")
    if skipped:
        print(f"\n  ⚠️  Skipped domains (no data file): {', '.join(skipped)}")
        print(f"     Add .txt files to the data/ folder to include them.")
    print()


if __name__ == "__main__":
    main()
