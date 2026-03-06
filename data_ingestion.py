"""
data_ingestion.py — Load and extract text from multiple file formats.

Supported formats:
  .txt   → read directly
  .pdf   → extract text from each page
  .java  → extract code + comments + docstrings
  .yaml  → parse and pretty-print structure
  .json  → parse and pretty-print structure
  .py    → Python source code
  .md    → Markdown (strip to plain text or keep as-is)
  .xml   → strip tags, extract content
  .csv   → convert rows to readable text

Usage:
    from data_ingestion import DataIngestionPipeline

    pipeline = DataIngestionPipeline()
    text = pipeline.ingest_directory("data/")
    # 
    text = pipeline.ingest_files(["doc.pdf", "config.yaml", "Main.java"])
"""

import os
import json
import yaml
import re
import csv
import io
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Individual extractors
# ---------------------------------------------------------------------------

def extract_txt(path: str) -> str:
    """Plain text — read directly."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def extract_pdf(path: str) -> str:
    """Extract text from PDF using PyMuPDF (fitz) or pdfplumber as fallback."""
    text_parts = []

    # Try PyMuPDF first (fastest, best quality)
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(path)
        for page_num, page in enumerate(doc, start=1):
            page_text = page.get_text("text")
            if page_text.strip():
                text_parts.append(f"--- Page {page_num} ---\n{page_text}")
        doc.close()
        print(f"  [PDF] Extracted {len(doc)} pages via PyMuPDF: {Path(path).name}")
        return "\n\n".join(text_parts)
    except ImportError:
        pass

    # Fallback: pdfplumber
    try:
        import pdfplumber
        with pdfplumber.open(path) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                page_text = page.extract_text() or ""
                if page_text.strip():
                    text_parts.append(f"--- Page {page_num} ---\n{page_text}")
        print(f"  [PDF] Extracted via pdfplumber: {Path(path).name}")
        return "\n\n".join(text_parts)
    except ImportError:
        pass

    # Last resort: pypdf
    try:
        from pypdf import PdfReader
        reader = PdfReader(path)
        for page_num, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            if page_text.strip():
                text_parts.append(f"--- Page {page_num} ---\n{page_text}")
        print(f"  [PDF] Extracted via pypdf: {Path(path).name}")
        return "\n\n".join(text_parts)
    except ImportError:
        raise ImportError(
            "No PDF library found. Install one:\n"
            "  pip install pymupdf          ← recommended\n"
            "  pip install pdfplumber\n"
            "  pip install pypdf"
        )


def extract_java(path: str) -> str:
    """
    Extract Java source code with structured annotation.
    Preserves: class/method declarations, Javadoc, comments, logic.
    """
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        source = f.read()

    lines = source.splitlines()
    filename = Path(path).stem

    # Build a header summarizing what's in the file
    header_parts = [f"// File: {Path(path).name}"]

    # Extract package and imports
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("package ") or stripped.startswith("import "):
            header_parts.append(stripped)

    header = "\n".join(header_parts)
    return f"{header}\n\n{source}"


def extract_yaml(path: str) -> str:
    """
    Parse YAML and render as annotated plain text, preserving structure context.
    """
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        raw = f.read()

    text_parts = [f"# YAML File: {Path(path).name}", ""]

    try:
        # Load all documents (handles multi-doc YAML with ---)
        docs = list(yaml.safe_load_all(raw))

        for doc_idx, data in enumerate(docs):
            if data is None:
                continue
            if len(docs) > 1:
                text_parts.append(f"# Document {doc_idx + 1}")

            # Flatten YAML into human-readable key: value lines
            flat_lines = _flatten_yaml(data, prefix="")
            text_parts.extend(flat_lines)
            text_parts.append("")

    except yaml.YAMLError:
        # If YAML is invalid, just return raw text
        text_parts.append("# (Raw YAML — parse error, included as-is)")
        text_parts.append(raw)

    return "\n".join(text_parts)


def _flatten_yaml(obj, prefix: str = "", depth: int = 0) -> list[str]:
    """Recursively flatten a YAML object to readable lines."""
    lines = []
    indent = "  " * depth

    if isinstance(obj, dict):
        for key, value in obj.items():
            full_key = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, (dict, list)):
                lines.append(f"{indent}{key}:")
                lines.extend(_flatten_yaml(value, full_key, depth + 1))
            else:
                lines.append(f"{indent}{key}: {value}")
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            if isinstance(item, (dict, list)):
                lines.append(f"{indent}- ")
                lines.extend(_flatten_yaml(item, f"{prefix}[{i}]", depth + 1))
            else:
                lines.append(f"{indent}- {item}")
    else:
        lines.append(f"{indent}{obj}")

    return lines


def extract_json(path: str) -> str:
    """
    Parse JSON and render as annotated plain text.
    Handles both objects and arrays at the root.
    """
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        raw = f.read()

    text_parts = [f"// JSON File: {Path(path).name}", ""]

    try:
        data = json.loads(raw)

        # Pretty-print the full JSON for context
        pretty = json.dumps(data, indent=2, ensure_ascii=False)
        text_parts.append(pretty)

        # Also add a flattened key=value summary for arrays/objects
        if isinstance(data, (dict, list)):
            text_parts.append("\n// Flattened summary:")
            flat = _flatten_json(data)
            text_parts.extend(flat[:200])  # cap at 200 lines for very large JSONs

    except json.JSONDecodeError:
        text_parts.append("// (Raw JSON — parse error, included as-is)")
        text_parts.append(raw)

    return "\n".join(text_parts)


def _flatten_json(obj, prefix: str = "", depth: int = 0) -> list[str]:
    """Recursively flatten JSON to key=value lines."""
    lines = []
    if depth > 10:
        return ["  ..."]  # prevent infinite depth

    if isinstance(obj, dict):
        for key, value in obj.items():
            full_key = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, (dict, list)):
                lines.extend(_flatten_json(value, full_key, depth + 1))
            else:
                lines.append(f"{full_key} = {json.dumps(value)}")
    elif isinstance(obj, list):
        for i, item in enumerate(obj[:50]):  # cap lists at 50 items
            full_key = f"{prefix}[{i}]"
            if isinstance(item, (dict, list)):
                lines.extend(_flatten_json(item, full_key, depth + 1))
            else:
                lines.append(f"{full_key} = {json.dumps(item)}")
    else:
        lines.append(f"{prefix} = {json.dumps(obj)}")

    return lines


def extract_python(path: str) -> str:
    """Python source — read directly (already plain text)."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        source = f.read()
    return f"# File: {Path(path).name}\n\n{source}"


def extract_markdown(path: str) -> str:
    """Markdown — strip formatting symbols for cleaner training text."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()

    # Remove code fences but keep the code content
    text = re.sub(r"```[a-zA-Z]*\n", "", text)
    text = re.sub(r"```", "", text)

    # Remove image tags
    text = re.sub(r"!\[.*?\]\(.*?\)", "", text)

    # Convert links to just the label
    text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", "", text)

    # Remove excess blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def extract_xml(path: str) -> str:
    """Strip XML tags, extract text content."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        raw = f.read()
    # Remove XML/HTML tags
    text = re.sub(r"<[^>]+>", " ", raw)
    # Collapse whitespace
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_csv(path: str) -> str:
    """Convert CSV rows to natural-language sentences for training."""
    text_parts = [f"# CSV File: {Path(path).name}", ""]

    with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []

        for i, row in enumerate(reader):
            if i >= 5000:  # cap at 5000 rows for very large CSVs
                text_parts.append(f"... (truncated, {i} rows processed)")
                break
            # Convert each row to a sentence: "key: value, key: value, ..."
            parts = [f"{k}: {v}" for k, v in row.items() if v.strip()]
            text_parts.append(", ".join(parts) + ".")

    return "\n".join(text_parts)


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

# Map file extensions to extractor functions
EXTRACTORS = {
    ".txt": extract_txt,
    ".pdf": extract_pdf,
    ".java": extract_java,
    ".yaml": extract_yaml,
    ".yml": extract_yaml,
    ".json": extract_json,
    ".py": extract_python,
    ".md": extract_markdown,
    ".markdown": extract_markdown,
    ".xml": extract_xml,
    ".html": extract_xml,  # reuse XML stripper
    ".htm": extract_xml,
    ".csv": extract_csv,
}


def extract_file(path: str) -> Optional[str]:
    """
    Extract text from any supported file.

    Returns None if the file type is not supported or extraction fails.
    """
    ext = Path(path).suffix.lower()
    extractor = EXTRACTORS.get(ext)

    if extractor is None:
        print(f"  [Skip] Unsupported format: {Path(path).name}")
        return None

    try:
        text = extractor(path)
        if not text or not text.strip():
            print(f"  [Empty] No text extracted: {Path(path).name}")
            return None
        return text
    except Exception as e:
        print(f"  [Error] {Path(path).name}: {e}")
        return None


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class DataIngestionPipeline:
    """
    Orchestrates loading, extracting, and combining text from many files.

    Usage:
        pipeline = DataIngestionPipeline()

        # From a directory (recursive)
        text = pipeline.ingest_directory("data/")

        # From a list of specific files
        text = pipeline.ingest_files(["doc.pdf", "config.yaml", "Main.java"])

        # Save combined text
        pipeline.save("data/combined_training.txt")
    """

    def __init__(self, separator: str = "\n\n" + "=" * 60 + "\n\n"):
        self.separator = separator  # Between file contents
        self.documents: list[dict] = []  # {path, text, chars}
        self.failed: list[str] = []

    def ingest_file(self, path: str) -> Optional[str]:
        """Extract and store text from a single file."""
        text = extract_file(path)
        if text:
            self.documents.append({
                "path": path,
                "text": text,
                "chars": len(text),
            })
            print(f"  ✅ {Path(path).name} — {len(text):,} chars")
            return text
        else:
            self.failed.append(path)
            return None

    def ingest_files(self, paths: list[str]) -> str:
        """Extract text from a list of file paths and combine."""
        print(f"\n[Ingestion] Processing {len(paths)} files...\n")
        for path in paths:
            self.ingest_file(path)
        return self.combined_text()

    def ingest_directory(
            self,
            directory: str,
            extensions: Optional[list[str]] = None,
            recursive: bool = True,
    ) -> str:
        """
        Walk a directory and extract text from all supported files.

        Args:
            directory:  root directory to scan
            extensions: optional list of extensions to include e.g. ['.pdf', '.java']
                        if None, all supported types are included
            recursive:  whether to scan subdirectories
        """
        root = Path(directory)
        if not root.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")

        # Collect files
        if recursive:
            all_files = list(root.rglob("*"))
        else:
            all_files = list(root.glob("*"))

        # Filter to supported / requested extensions
        allowed_exts = set(extensions) if extensions else set(EXTRACTORS.keys())
        files = [f for f in all_files if f.is_file() and f.suffix.lower() in allowed_exts]
        files.sort()

        print(f"\n[Ingestion] Found {len(files)} files in '{directory}'\n")
        for f in files:
            self.ingest_file(str(f))

        return self.combined_text()

    def combined_text(self) -> str:
        """Join all extracted texts with separators."""
        return self.separator.join(doc["text"] for doc in self.documents)

    def save(self, output_path: str) -> None:
        """Save combined text to a .txt file for training."""
        text = self.combined_text()
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"\n[Ingestion] Saved combined text → {output_path}")
        self.print_summary()

    def print_summary(self) -> None:
        """Print a summary of all ingested files."""
        total_chars = sum(d["chars"] for d in self.documents)
        print(f"\n{'=' * 55}")
        print(f"  Ingestion Summary")
        print(f"{'=' * 55}")
        print(f"  Files processed : {len(self.documents)}")
        print(f"  Files failed    : {len(self.failed)}")
        print(f"  Total characters: {total_chars:,}")
        print(f"  Est. tokens     : ~{total_chars // 4:,}")
        print(f"{'=' * 55}")

        # Breakdown by extension
        from collections import Counter
        ext_counts = Counter(Path(d["path"]).suffix.lower() for d in self.documents)
        print(f"\n  By file type:")
        for ext, count in sorted(ext_counts.items()):
            chars = sum(d["chars"] for d in self.documents if Path(d["path"]).suffix.lower() == ext)
            print(f"    {ext:<8}  {count:>4} files   {chars:>10,} chars")

        if self.failed:
            print(f"\n  Failed files:")
            for f in self.failed:
                print(f"    ✗ {f}")
        print()
