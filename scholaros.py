"""
scholaros.py — Academic paper ingestion pipeline for NeuronVault.

Usage:
    python scholaros.py "C:\\path\\to\\paper.pdf"

What it does:
    1. Extracts all text from the PDF using pypdf
    2. Sends the text to GPT-4o-mini (via GitHub Models) for structured analysis
    3. Creates a main summary note, one note per key concept, and a quiz note
    4. Runs neuron_engine.py to rewire the knowledge graph

Requires: pip install openai pypdf
Requires: GITHUB_TOKEN environment variable set
"""

import os
import sys
import json
import re
import subprocess
from datetime import datetime
from pathlib import Path

from pypdf import PdfReader
from openai import OpenAI

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

VAULT_PATH = Path(r"C:\Users\11SEV\OneDrive\Desktop\NeuronValut")

# neuron_engine.py reads from this subfolder — all notes go here
NOTES_DIR = VAULT_PATH / "NeuronVault"

NEURON_ENGINE = VAULT_PATH / "neuron_engine.py"

MODEL_NAME = "gpt-4o-mini"

# GitHub Models free tier has an ~8k token limit per request.
# 800 words of paper text + ~150 word prompt stays well under that ceiling.
MAX_WORDS = 800

# ---------------------------------------------------------------------------
# GitHub Models client
# ---------------------------------------------------------------------------

if "GITHUB_TOKEN" not in os.environ:
    print("[error] GITHUB_TOKEN environment variable is not set.")
    sys.exit(1)

client = OpenAI(
    base_url="https://models.inference.ai.azure.com",
    api_key=os.environ["GITHUB_TOKEN"],
)


# ---------------------------------------------------------------------------
# Step 1: Validate CLI argument
# ---------------------------------------------------------------------------

def get_pdf_path() -> Path:
    """Parse and validate the PDF path from command-line arguments."""
    if len(sys.argv) < 2:
        print("[error] No PDF path provided.")
        print("Usage: python scholaros.py \"C:\\path\\to\\paper.pdf\"")
        sys.exit(1)

    path = Path(sys.argv[1])

    if not path.exists():
        print(f"[error] File not found: {path}")
        sys.exit(1)

    if path.suffix.lower() != ".pdf":
        print(f"[error] Expected a .pdf file, got: {path.suffix}")
        sys.exit(1)

    return path


# ---------------------------------------------------------------------------
# Step 2: Extract text from PDF
# ---------------------------------------------------------------------------

def _words(text: str) -> list[str]:
    return text.split()


def _first_n_words(text: str, n: int) -> str:
    return " ".join(_words(text)[:n])


def extract_pdf_text(pdf_path: Path) -> tuple[str, str]:
    """
    Extract text from the PDF and return (text_for_gpt, source_label).

    Priority:
      1. Text between "Abstract" and "Introduction" headings, capped at MAX_WORDS.
      2. If Abstract heading not found, first MAX_WORDS words of the full text.
    """
    print(f"[pdf] Opening: {pdf_path.name}")
    reader = PdfReader(str(pdf_path))
    total_pages = len(reader.pages)
    print(f"[pdf] {total_pages} pages found — extracting text …")

    chunks = []
    for i, page in enumerate(reader.pages, start=1):
        chunks.append(page.extract_text() or "")
        if i % 10 == 0 or i == total_pages:
            print(f"[pdf] Extracted {i}/{total_pages} pages", end="\r")
    print()

    full_text = "\n".join(chunks).strip()

    if not full_text:
        print("[error] No text could be extracted from this PDF.")
        print("        It may be a scanned image PDF — try an OCR tool first.")
        sys.exit(1)

    print(f"[pdf] {len(_words(full_text)):,} total words in document")

    # Try to find the Abstract heading and grab text until Introduction heading
    abstract_match = re.search(r"(?:^|\n)Abstract\s*\n", full_text, re.IGNORECASE)
    intro_match    = re.search(r"(?:^|\n)(?:\d[\.\s]+)?Introduction\s*\n", full_text, re.IGNORECASE)

    if abstract_match:
        start = abstract_match.end()
        # Stop at Introduction if it appears after Abstract, otherwise take all
        end = intro_match.start() if (intro_match and intro_match.start() > start) else len(full_text)
        abstract_text = full_text[start:end].strip()
        text_for_gpt  = _first_n_words(abstract_text, MAX_WORDS)
        label         = f"Abstract ({len(_words(text_for_gpt))} words)"
    else:
        # No Abstract heading found — fall back to first MAX_WORDS words
        text_for_gpt = _first_n_words(full_text, MAX_WORDS)
        label        = f"First {len(_words(text_for_gpt))} words (Abstract heading not found)"

    print(f"[pdf] Sending {len(_words(text_for_gpt))} words to GPT  [{label}]")
    return text_for_gpt, label


# ---------------------------------------------------------------------------
# Step 3: Send to GPT-4o-mini and get structured analysis
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
Return ONLY a JSON object with these keys (no markdown, no extra text):
"title": paper title
"summary": 3-sentence student-friendly summary
"key_concepts": list of 8 objects, each {"name": "2-5 word title", "explanation": "one sentence"}
"prerequisites": one short paragraph on what the reader needs to know first
"quiz": list of 5 objects, each {"question": "...", "answer": "..."}
"""


def analyse_paper(text: str) -> dict:
    """
    Send the extracted PDF text to GPT-4o-mini and parse the returned JSON.
    Returns the structured metadata dict.
    """
    print("[gpt] Sending paper to GPT-4o-mini for analysis …")
    print("[gpt] This may take 20-60 seconds for a full paper …")

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": text},
        ],
        temperature=0.2,    # low temp → consistent structured output
    )

    raw = response.choices[0].message.content.strip()

    # Strip accidental markdown code fences the model sometimes adds
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        print(f"[error] GPT returned invalid JSON:\n{raw[:500]}")
        raise SystemExit(1) from exc

    # Validate all required top-level keys exist
    required = ("title", "summary", "key_concepts", "prerequisites", "quiz")
    for key in required:
        if key not in data:
            print(f"[error] Missing key '{key}' in GPT response")
            raise SystemExit(1)

    print(f"[gpt] Analysis complete — paper identified as: \"{data['title']}\"")
    return data


# ---------------------------------------------------------------------------
# Filename helper
# ---------------------------------------------------------------------------

def safe_filename(name: str) -> str:
    """Strip Windows-illegal characters and return a clean filename (no extension)."""
    clean = re.sub(r'[<>:"/\\|?*]', "", name).strip()
    clean = re.sub(r"\s+", " ", clean)
    return clean


# ---------------------------------------------------------------------------
# Step 5a: Create the main summary note
# ---------------------------------------------------------------------------

def create_main_note(data: dict, pdf_path: Path, source_label: str) -> Path:
    """
    Build [paper title].md containing:
      - Summary
      - Prerequisites
      - Key concepts table with links to individual concept notes
      - Link to the quiz note
      - A note on which part of the paper was analysed
    """
    title      = data["title"]
    summary    = data["summary"]
    prereqs    = data["prerequisites"]
    concepts   = data["key_concepts"]
    timestamp  = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    quiz_name  = safe_filename(f"{title} - Quiz")

    # Build the key concepts section — each concept links to its own note
    concept_lines = []
    for c in concepts:
        concept_note = safe_filename(c["name"])
        concept_lines.append(f"- [[{concept_note}]] — {c['explanation']}")
    concepts_block = "\n".join(concept_lines)

    content = (
        f"# {title}\n\n"
        f"**Ingested:** {timestamp}  \n"
        f"**Source:** `{pdf_path.name}`  \n"
        f"**Analysed from:** {source_label}\n\n"
        f"---\n\n"
        f"## Summary\n\n"
        f"{summary}\n\n"
        f"---\n\n"
        f"## Prerequisites\n\n"
        f"{prereqs}\n\n"
        f"---\n\n"
        f"## Key Concepts\n\n"
        f"{concepts_block}\n\n"
        f"---\n\n"
        f"## Quiz\n\n"
        f"Test your understanding → [[{quiz_name}]]\n"
    )

    filepath = NOTES_DIR / f"{safe_filename(title)}.md"
    filepath.write_text(content, encoding="utf-8")
    print(f"[note] Main note created    → {filepath.name}")
    return filepath


# ---------------------------------------------------------------------------
# Step 5b: Create one note per key concept
# ---------------------------------------------------------------------------

def create_concept_notes(data: dict) -> list[Path]:
    """
    For each of the 8 key concepts, create a dedicated .md note that:
      - Explains the concept
      - Links back to the main paper note
    """
    title = data["title"]
    main_note_name = safe_filename(title)
    created = []

    for c in data["key_concepts"]:
        concept_name = c["name"]
        explanation  = c["explanation"]
        filename     = safe_filename(concept_name)
        filepath     = NOTES_DIR / f"{filename}.md"
        timestamp    = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        if filepath.exists():
            # Concept note already exists (from a previous paper) — append a new entry
            addition = (
                f"\n---\n\n"
                f"## Referenced in: [[{main_note_name}]]\n\n"
                f"*Added {timestamp}*\n\n"
                f"{explanation}\n"
            )
            with open(filepath, "a", encoding="utf-8") as f:
                f.write(addition)
            print(f"[note] Concept appended      → {filepath.name}")
        else:
            content = (
                f"# {concept_name}\n\n"
                f"*Created {timestamp}*\n\n"
                f"## Definition\n\n"
                f"{explanation}\n\n"
                f"---\n\n"
                f"## Source\n\n"
                f"First encountered in [[{main_note_name}]]\n"
            )
            filepath.write_text(content, encoding="utf-8")
            print(f"[note] Concept note created  → {filepath.name}")

        created.append(filepath)

    return created


# ---------------------------------------------------------------------------
# Step 5c: Create the quiz note
# ---------------------------------------------------------------------------

def create_quiz_note(data: dict) -> Path:
    """
    Build [paper title] - Quiz.md with all 5 Q&A pairs in collapsible blocks.
    """
    title     = data["title"]
    quiz      = data["quiz"]
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    main_note = safe_filename(title)

    lines = [
        f"# {title} — Quiz\n",
        f"*Generated {timestamp}*\n",
        f"Back to paper → [[{main_note}]]\n",
        f"\n---\n",
    ]

    for i, item in enumerate(quiz, start=1):
        lines.append(f"\n## Q{i}: {item['question']}\n")
        lines.append(f"\n**Answer:** {item['answer']}\n")

    content = "\n".join(lines)
    filename = f"{safe_filename(title)} - Quiz.md"
    filepath = NOTES_DIR / filename
    filepath.write_text(content, encoding="utf-8")
    print(f"[note] Quiz note created     → {filepath.name}")
    return filepath


# ---------------------------------------------------------------------------
# Step 6: Run neuron_engine.py to rewire the graph
# ---------------------------------------------------------------------------

def rewire_graph() -> None:
    """
    Launch neuron_engine.py as a subprocess so it can compute similarity scores
    between the newly created notes and all existing vault notes, then update
    backlinks and neuron_weights.json accordingly.
    """
    print("\n[engine] Running neuron_engine.py to rewire the graph …")
    try:
        result = subprocess.run(
            [sys.executable, str(NEURON_ENGINE)],
            capture_output=True,
            text=True,
            env=os.environ,    # pass GITHUB_TOKEN through to the subprocess
            timeout=300,       # 5-minute ceiling for large vaults
        )
        for line in (result.stdout or "").strip().splitlines():
            print(f"  [engine] {line}")
        if result.returncode != 0:
            print(f"[warn] neuron_engine.py exited with code {result.returncode}")
            if result.stderr:
                print(f"  [engine stderr] {result.stderr.strip()}")
    except subprocess.TimeoutExpired:
        print("[warn] neuron_engine.py timed out — run it manually to rewire the graph")
    except Exception as exc:
        print(f"[error] Could not run neuron_engine.py: {exc}")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    print("=== ScholarOS ===\n")

    # Step 1: get and validate PDF path
    pdf_path = get_pdf_path()

    # Step 2: extract text from PDF — returns (text, label describing what was used)
    text, source_label = extract_pdf_text(pdf_path)

    # Step 3: analyse with GPT-4o-mini
    data = analyse_paper(text)

    # Step 4: ensure notes directory exists
    NOTES_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n[notes] Writing notes to: {NOTES_DIR}\n")

    # Step 5a: main summary note (source_label appears in the note's frontmatter)
    create_main_note(data, pdf_path, source_label)

    # Step 5b: one note per key concept
    create_concept_notes(data)

    # Step 5c: quiz note
    create_quiz_note(data)

    total_notes = 1 + len(data["key_concepts"]) + 1
    print(f"\n[done] {total_notes} notes created for \"{data['title']}\"")

    # Step 6: rewire the knowledge graph
    rewire_graph()

    print("\n=== ScholarOS complete ===")


if __name__ == "__main__":
    main()
