"""
memoryos.py — Background memory capture daemon for NeuronVault.

Usage:
  pythonw memoryos.py        ← silent background (no console window)
  python   memoryos.py        ← visible console (for debugging)

Requires: pip install openai pyperclip keyboard pywin32
Requires: GITHUB_TOKEN environment variable set
Requires: Run as Administrator (keyboard library needs it for global hotkeys)

Hotkey: Ctrl+Shift+M
  → copies whatever text you have selected anywhere on screen
  → sends it to GPT-4o-mini
  → creates or updates a .md note in NeuronVault/
  → rewires the graph via neuron_engine.py
"""

import os
import sys
import json
import time
import re
import subprocess
import threading
from datetime import datetime
from pathlib import Path

import keyboard
import pyperclip
import win32clipboard
import win32con
import win32api
from openai import OpenAI

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Root of the vault (where neuron_engine.py lives)
VAULT_PATH = Path(r"C:\Users\11SEV\OneDrive\Desktop\NeuronValut")

# Notes directory — must match what neuron_engine.py reads from
NOTES_DIR = VAULT_PATH / "NeuronVault"

# Path to the graph engine script
NEURON_ENGINE = VAULT_PATH / "neuron_engine.py"

# Minimum word count — shorter selections are ignored
MIN_WORDS = 5

# How long (seconds) to wait after simulating Ctrl+C before reading clipboard
CLIPBOARD_DELAY = 0.15

# ---------------------------------------------------------------------------
# GitHub Models client (OpenAI-compatible endpoint)
# ---------------------------------------------------------------------------

# GITHUB_TOKEN must be set in your environment before running
if "GITHUB_TOKEN" not in os.environ:
    print("[error] GITHUB_TOKEN environment variable is not set. Exiting.")
    sys.exit(1)

client = OpenAI(
    base_url="https://models.inference.ai.azure.com",
    api_key=os.environ["GITHUB_TOKEN"],
)

MODEL_NAME = "gpt-4o-mini"


# ---------------------------------------------------------------------------
# Step 1: Grab the currently selected text via clipboard
# ---------------------------------------------------------------------------

def get_selected_text() -> str:
    """
    Snapshots the clipboard, sends Ctrl+C to copy the selection,
    reads the new clipboard value, then restores the original clipboard.
    Returns the selected text, or "" if nothing was selected.
    """
    # Save whatever is currently on the clipboard so we can restore it later
    original = _clipboard_snapshot()

    # Simulate Ctrl+C — tells the active window to copy the selection
    keyboard.send("ctrl+c")

    # Give the OS time to complete the copy before we read the clipboard
    time.sleep(CLIPBOARD_DELAY)

    # Read what was just copied
    selected = ""
    try:
        selected = pyperclip.paste() or ""
    except Exception as exc:
        print(f"[error] Could not read clipboard: {exc}")

    # Restore the original clipboard contents
    _clipboard_restore(original)

    return selected.strip()


def _clipboard_snapshot() -> bytes | None:
    """
    Return the raw bytes of the current CF_UNICODETEXT clipboard entry,
    or None if the clipboard is empty / holds non-text data.
    Uses win32clipboard for reliable binary round-trip.
    """
    try:
        win32clipboard.OpenClipboard()
        if win32clipboard.IsClipboardFormatAvailable(win32con.CF_UNICODETEXT):
            data = win32clipboard.GetClipboardData(win32con.CF_UNICODETEXT)
            win32clipboard.CloseClipboard()
            return data
        win32clipboard.CloseClipboard()
    except Exception:
        pass
    return None


def _clipboard_restore(original) -> None:
    """Restore the clipboard to the value captured by _clipboard_snapshot."""
    if original is None:
        return
    try:
        win32clipboard.OpenClipboard()
        win32clipboard.EmptyClipboard()
        win32clipboard.SetClipboardData(win32con.CF_UNICODETEXT, original)
        win32clipboard.CloseClipboard()
    except Exception as exc:
        print(f"[warn] Could not restore clipboard: {exc}")


# ---------------------------------------------------------------------------
# Step 2: Word-count gate
# ---------------------------------------------------------------------------

def word_count(text: str) -> int:
    """Return the number of whitespace-separated tokens in text."""
    return len(text.split())


# ---------------------------------------------------------------------------
# Step 3: Ask GPT-4o-mini to extract concept metadata
# ---------------------------------------------------------------------------

def extract_metadata(text: str) -> dict:
    """
    Send the selected text to GPT-4o-mini and get back a JSON object with:
      - concept : 2–4 word title
      - summary : one sentence
      - tags    : list of 3 related concepts
    Raises ValueError if the model returns something unparseable.
    """
    system_prompt = (
        "You are a knowledge extraction assistant. "
        "Given a piece of text, return ONLY a JSON object with exactly these keys:\n"
        '  "concept" : a clean 2–4 word title for the core idea (title case, no punctuation)\n'
        '  "summary" : one concise sentence describing the idea\n'
        '  "tags"    : a JSON array of exactly 3 related concept strings\n'
        "Return nothing outside the JSON object — no markdown fences, no explanation."
    )

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": text},
        ],
        # Keep temperature low for deterministic structured output
        temperature=0.2,
    )

    raw = response.choices[0].message.content.strip()

    # Strip accidental markdown code fences if the model added them
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)

    try:
        metadata = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"GPT returned invalid JSON: {raw!r}") from exc

    # Validate required keys
    for key in ("concept", "summary", "tags"):
        if key not in metadata:
            raise ValueError(f"Missing key '{key}' in GPT response: {metadata}")

    return metadata


# ---------------------------------------------------------------------------
# Step 4 / 5: Sanitise concept name → filename
# ---------------------------------------------------------------------------

def concept_to_filename(concept: str) -> str:
    """
    Convert a concept title to a safe .md filename.
    'Neural Networks Basics' → 'Neural Networks Basics.md'
    """
    # Strip characters that Windows disallows in filenames
    safe = re.sub(r'[<>:"/\\|?*]', "", concept).strip()
    # Collapse multiple spaces
    safe = re.sub(r"\s+", " ", safe)
    return f"{safe}.md"


# ---------------------------------------------------------------------------
# Step 6: Create a new note
# ---------------------------------------------------------------------------

def create_note(filepath: Path, metadata: dict, original_text: str) -> None:
    """Write a brand-new .md file with frontmatter, summary, tags, and captured text."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tags_inline = ", ".join(f"#{t.replace(' ', '_')}" for t in metadata["tags"])

    content = (
        f"# {metadata['concept']}\n\n"
        f"**Summary:** {metadata['summary']}\n\n"
        f"**Tags:** {tags_inline}\n\n"
        f"---\n\n"
        f"## Captured — {timestamp}\n\n"
        f"{original_text}\n"
    )

    filepath.write_text(content, encoding="utf-8")
    print(f"[create] New note → {filepath.name}")


# ---------------------------------------------------------------------------
# Step 7: Append to an existing note
# ---------------------------------------------------------------------------

def append_to_note(filepath: Path, original_text: str) -> None:
    """Append a new timestamped capture block at the bottom of an existing note."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    addition = f"\n## Captured — {timestamp}\n\n{original_text}\n"

    with open(filepath, "a", encoding="utf-8") as f:
        f.write(addition)

    print(f"[append] Added entry to existing note → {filepath.name}")


# ---------------------------------------------------------------------------
# Step 8: Run neuron_engine.py to rewire the graph
# ---------------------------------------------------------------------------

def rewire_graph() -> None:
    """
    Run neuron_engine.py as a subprocess so it can update backlinks
    and neuron_weights.json with the newly created or updated note.
    Inherits the current environment (including GITHUB_TOKEN).
    """
    print("[engine] Running neuron_engine.py …")
    try:
        result = subprocess.run(
            [sys.executable, str(NEURON_ENGINE)],
            capture_output=True,
            text=True,
            env=os.environ,          # pass GITHUB_TOKEN through to the subprocess
            timeout=120,             # bail if it hangs for more than 2 minutes
        )
        if result.stdout:
            # Prefix each line so it's clear it came from the engine
            for line in result.stdout.strip().splitlines():
                print(f"  [engine] {line}")
        if result.returncode != 0:
            print(f"[warn] neuron_engine.py exited with code {result.returncode}")
            if result.stderr:
                print(f"  [engine stderr] {result.stderr.strip()}")
    except subprocess.TimeoutExpired:
        print("[warn] neuron_engine.py timed out — skipping graph rewire")
    except Exception as exc:
        print(f"[error] Could not run neuron_engine.py: {exc}")


# ---------------------------------------------------------------------------
# Main handler — called every time Ctrl+Shift+M is pressed
# ---------------------------------------------------------------------------

def on_hotkey() -> None:
    """
    Full capture pipeline:
      grab text → validate → extract metadata → save note → rewire graph
    Runs in a background thread so the hotkey listener stays responsive.
    """
    print("\n[hotkey] Ctrl+Shift+M triggered")

    # Step 1: grab selected text
    text = get_selected_text()

    if not text:
        print("[skip] Clipboard empty — nothing was selected")
        return

    # Step 2: word-count gate
    if word_count(text) < MIN_WORDS:
        print(f"[skip] Select more text ({word_count(text)} words, need {MIN_WORDS}+)")
        return

    print(f"[captured] {word_count(text)} words: {text[:60]}{'…' if len(text) > 60 else ''}")

    # Step 3: GPT metadata extraction
    try:
        metadata = extract_metadata(text)
    except Exception as exc:
        print(f"[error] Metadata extraction failed: {exc}")
        return

    print(f"[metadata] concept='{metadata['concept']}' | tags={metadata['tags']}")

    # Step 4/5: resolve file path
    filename = concept_to_filename(metadata["concept"])
    filepath = NOTES_DIR / filename

    # Step 6 or 7: create or append
    if filepath.exists():
        append_to_note(filepath, text)
    else:
        create_note(filepath, metadata, text)

    # Step 8: rewire the graph
    rewire_graph()

    print("[done] Memory captured and graph updated.")


def on_hotkey_threaded() -> None:
    """Wrap the handler in a daemon thread so the hotkey listener never blocks."""
    t = threading.Thread(target=on_hotkey, daemon=True)
    t.start()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Ensure the notes directory exists
    NOTES_DIR.mkdir(parents=True, exist_ok=True)

    print("=== MemoryOS running ===")
    print(f"  Vault : {NOTES_DIR}")
    print(f"  Model : {MODEL_NAME}")
    print(f"  Hotkey: Ctrl+Shift+M")
    print("  Press Ctrl+C in this terminal to stop.\n")

    # Register the global hotkey — works even when Obsidian is in focus
    keyboard.add_hotkey("ctrl+shift+m", on_hotkey_threaded, suppress=True)

    # Block the main thread forever; daemon threads handle all work
    keyboard.wait()
