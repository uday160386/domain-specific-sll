"""
prepare_data.py — CLI tool to collect & prepare training data from multiple file types.

This script lets you point it at folders or specific files, extract all text,
and save a single combined .txt file ready for training.

Examples:
    # Ingest an entire project folder
    python prepare_data.py --dir my_project/

    # Ingest specific files
    python prepare_data.py --files doc.pdf config.yaml Main.java data.json

    # Only ingest certain file types from a folder
    python prepare_data.py --dir my_project/ --ext .java .yaml .json

    # Ingest + train in one step
    python prepare_data.py --dir my_project/ --train
"""

import argparse
import sys
from pathlib import Path
from data_ingestion import DataIngestionPipeline, EXTRACTORS


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare training data from PDF, Java, YAML, JSON and more",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    # Input sources
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dir", type=str,
                        help="Directory to recursively scan for files")
    source.add_argument("--files", nargs="+",
                        help="Specific files to ingest")

    # Filtering
    parser.add_argument("--ext", nargs="+", default=None,
                        help="File extensions to include (e.g. --ext .pdf .java .yaml)")
    parser.add_argument("--no-recursive", action="store_true",
                        help="Don't scan subdirectories (only with --dir)")

    # Output
    parser.add_argument("--output", type=str, default="data/combined_training.txt",
                        help="Output .txt file path (default: data/combined_training.txt)")

    # Optional: kick off training after prep
    parser.add_argument("--train", action="store_true",
                        help="Immediately train the SLM after data preparation")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--d_model", type=int, default=256)

    return parser.parse_args()


def main():
    args = parse_args()

    print("\n" + "=" * 60)
    print("  SLM Data Preparation Pipeline")
    print("=" * 60)

    supported = sorted(EXTRACTORS.keys())
    print(f"\n  Supported formats: {', '.join(supported)}\n")

    pipeline = DataIngestionPipeline()

    # ---------------------------------------------------------------
    # Ingest files
    # ---------------------------------------------------------------
    if args.dir:
        extensions = args.ext  # None means all supported
        if extensions:
            # Normalize: ensure leading dot
            extensions = [e if e.startswith(".") else f".{e}" for e in extensions]
            print(f"  Filtering to: {extensions}")
        pipeline.ingest_directory(
            directory=args.dir,
            extensions=extensions,
            recursive=not args.no_recursive,
        )
    else:
        pipeline.ingest_files(args.files)

    if not pipeline.documents:
        print("\n❌ No text was extracted. Check your file paths and formats.")
        sys.exit(1)

    # ---------------------------------------------------------------
    # Save combined text
    # ---------------------------------------------------------------
    pipeline.save(args.output)
    print(f"✅ Combined training text saved to: {args.output}")

    # ---------------------------------------------------------------
    # Optionally train
    # ---------------------------------------------------------------
    if args.train:
        print("\n" + "=" * 60)
        print("  Starting SLM Training...")
        print("=" * 60 + "\n")

        import subprocess
        cmd = [
            sys.executable, "train.py",
            "--data", args.output,
            "--epochs", str(args.epochs),
            "--d_model", str(args.d_model),
        ]
        print(f"  Running: {' '.join(cmd)}\n")
        subprocess.run(cmd)


if __name__ == "__main__":
    main()
