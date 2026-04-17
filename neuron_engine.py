"""
neuron_engine.py — Semantic backlink engine for NeuronVault.

How it works:
  1. Reads every .md file in the vault.
  2. Sends each note's content to gpt-4o-mini (via GitHub Models) and asks for a concept summary.
  3. Compares every pair of summaries via gpt-4o-mini to get a similarity score (0–1).
  4. If score >= 0.6, writes a [[backlink]] into both notes under ## Neural Connections.
  5. Persists every link + strength in neuron_weights.json.
  6. On each run:
       - Links still above threshold: strength += 0.1
       - Links that no longer score >= 0.6: strength -= 0.2
       - Links whose strength drops below 0.2: backlink is removed.
  7. Stamps LAST_RUN in the JSON.
"""

import os
import json
import re
import itertools
from datetime import datetime, timezone
from pathlib import Path

from openai import OpenAI

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

VAULT_DIR = Path(__file__).parent / "NeuronVault"
WEIGHTS_FILE = Path(__file__).parent / "neuron_weights.json"
SIMILARITY_THRESHOLD = 0.6
STRENGTH_REINFORCE = 0.1   # added when link still exists this run
STRENGTH_DECAY = 0.2       # subtracted when link is no longer above threshold
STRENGTH_MIN = 0.2         # links below this are pruned
INITIAL_STRENGTH = 1.0
NEURAL_SECTION_HEADER = "## Neural Connections"
MODEL_NAME = "gpt-4o-mini"

# ---------------------------------------------------------------------------
# GitHub Models setup — key must be in environment variable GITHUB_TOKEN
# ---------------------------------------------------------------------------

client = OpenAI(
    base_url="https://models.inference.ai.azure.com",
    api_key=os.environ["GITHUB_TOKEN"],
)


# ---------------------------------------------------------------------------
# Step 1: Read all .md files from the vault
# ---------------------------------------------------------------------------

def load_notes(vault_dir: Path) -> dict[str, str]:
    """Return {filename: raw_content} for every .md file in vault_dir."""
    notes = {}
    for md_file in sorted(vault_dir.glob("*.md")):
        notes[md_file.name] = md_file.read_text(encoding="utf-8")
    print(f"[load] Found {len(notes)} notes: {list(notes.keys())}")
    return notes


# ---------------------------------------------------------------------------
# Step 2: Extract concepts from each note via gpt-4o-mini
# ---------------------------------------------------------------------------

def extract_concepts(filename: str, content: str) -> str:
    """
    Ask gpt-4o-mini to summarise the key concepts in a note.
    Returns a plain-text concept summary used for comparison later.
    Strips the ## Neural Connections section so injected backlinks
    don't pollute the concept extraction.
    """
    # Remove previously injected Neural Connections section before analysis
    clean_content = strip_neural_section(content)
    if not clean_content.strip():
        return ""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a knowledge graph assistant. "
                    "Read the following note and list the key concepts, topics, and ideas it contains. "
                    "Be concise — output a plain comma-separated list of concepts only, no prose."
                ),
            },
            {
                "role": "user",
                "content": f"Note title: {filename}\n\n{clean_content}",
            },
        ],
    )
    concepts = response.choices[0].message.content.strip()
    print(f"[concepts] {filename}: {concepts[:80]}{'...' if len(concepts) > 80 else ''}")
    return concepts


# ---------------------------------------------------------------------------
# Step 3: Compare every pair and produce a similarity score 0–1
# ---------------------------------------------------------------------------

def compute_similarity(name_a: str, concepts_a: str, name_b: str, concepts_b: str) -> float:
    """
    Ask gpt-4o-mini to rate semantic similarity between two concept lists.
    Returns a float in [0, 1].
    """
    if not concepts_a or not concepts_b:
        return 0.0

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a semantic similarity judge. "
                    "Given two concept lists from two different notes, rate their conceptual overlap "
                    "on a scale from 0.0 (completely unrelated) to 1.0 (nearly identical topics). "
                    "Reply with a single decimal number only — nothing else."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Note A ({name_a}):\n{concepts_a}\n\n"
                    f"Note B ({name_b}):\n{concepts_b}"
                ),
            },
        ],
    )
    raw = response.choices[0].message.content.strip()

    # Parse the first float-like token from the response
    match = re.search(r"[0-9]+(?:\.[0-9]+)?", raw)
    if not match:
        print(f"[similarity] Could not parse score between {name_a} and {name_b}: '{raw}'")
        return 0.0

    score = float(match.group())
    score = max(0.0, min(1.0, score))  # clamp to [0, 1]
    print(f"[similarity] {name_a} <-> {name_b}: {score:.2f}")
    return score


# ---------------------------------------------------------------------------
# Helpers: read / write Neural Connections section in a note
# ---------------------------------------------------------------------------

def strip_neural_section(content: str) -> str:
    """Remove the ## Neural Connections block (and everything after it) from content."""
    idx = content.find(f"\n{NEURAL_SECTION_HEADER}")
    if idx == -1:
        idx = content.find(NEURAL_SECTION_HEADER)
        if idx == 0:
            return ""
        if idx == -1:
            return content
    return content[:idx].rstrip()


def get_neural_links(content: str) -> set[str]:
    """Return the set of [[link]] targets currently in the Neural Connections section."""
    idx = content.find(NEURAL_SECTION_HEADER)
    if idx == -1:
        return set()
    section = content[idx + len(NEURAL_SECTION_HEADER):]
    return set(re.findall(r"\[\[(.+?)\]\]", section))


def write_neural_section(content: str, links: set[str]) -> str:
    """
    Replace (or append) the ## Neural Connections section with the given links.
    If links is empty, the section is removed entirely.
    """
    base = strip_neural_section(content)
    if not links:
        return base

    sorted_links = sorted(links)
    link_lines = "\n".join(f"- [[{lnk}]]" for lnk in sorted_links)
    return f"{base}\n\n{NEURAL_SECTION_HEADER}\n{link_lines}"


# ---------------------------------------------------------------------------
# Step 5 / 6: Load and save neuron_weights.json
# ---------------------------------------------------------------------------

def load_weights() -> dict:
    """
    Load existing weights JSON, or return a fresh structure if none exists.
    Structure:
    {
      "LAST_RUN": "<ISO timestamp>",
      "links": {
        "NoteA.md|NoteB.md": { "strength": 1.0 }
      }
    }
    Keys are always stored as "alphabetically-first|alphabetically-second".
    """
    if WEIGHTS_FILE.exists():
        with open(WEIGHTS_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {"LAST_RUN": None, "links": {}}


def save_weights(weights: dict) -> None:
    """Persist weights to disk with a fresh LAST_RUN timestamp (UTC ISO 8601)."""
    weights["LAST_RUN"] = datetime.now(timezone.utc).isoformat()
    with open(WEIGHTS_FILE, "w", encoding="utf-8") as f:
        json.dump(weights, f, indent=2)
    print(f"[weights] Saved to {WEIGHTS_FILE}")


def link_key(name_a: str, name_b: str) -> str:
    """Canonical key: alphabetically ordered pair joined by |."""
    return "|".join(sorted([name_a, name_b]))


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main():
    # -- 1. Load notes -------------------------------------------------------
    notes = load_notes(VAULT_DIR)
    if len(notes) < 2:
        print("Need at least 2 notes to compute connections. Exiting.")
        return

    # -- 2. Extract concepts for every note ----------------------------------
    concepts: dict[str, str] = {}
    for filename, content in notes.items():
        concepts[filename] = extract_concepts(filename, content)

    # -- 3. Compare every pair and collect scores ----------------------------
    pair_scores: dict[str, float] = {}
    for name_a, name_b in itertools.combinations(notes.keys(), 2):
        key = link_key(name_a, name_b)
        score = compute_similarity(name_a, concepts[name_a], name_b, concepts[name_b])
        pair_scores[key] = score

    # -- 4 / 6. Update strengths; decide which links survive -----------------
    weights = load_weights()
    existing_links = weights.get("links", {})

    # Determine which links are active this run (score >= threshold)
    active_this_run: set[str] = {k for k, v in pair_scores.items() if v >= SIMILARITY_THRESHOLD}

    # All keys that appear either in existing weights or are newly active
    all_keys = set(existing_links.keys()) | active_this_run

    new_links: dict[str, dict] = {}
    for key in all_keys:
        prev_strength = existing_links.get(key, {}).get("strength", INITIAL_STRENGTH)

        if key in active_this_run:
            if key in existing_links:
                # Reinforce: link existed before and is still above threshold
                new_strength = round(prev_strength + STRENGTH_REINFORCE, 4)
            else:
                # Brand new link
                new_strength = INITIAL_STRENGTH
        else:
            # Link existed but is no longer above threshold — decay it
            new_strength = round(prev_strength - STRENGTH_DECAY, 4)

        if new_strength >= STRENGTH_MIN:
            new_links[key] = {"strength": new_strength, "score": pair_scores.get(key, 0.0)}
        else:
            # Strength too low — this link will be pruned (no entry = no backlink)
            print(f"[prune] Removing weak link: {key} (strength {new_strength:.2f})")

    weights["links"] = new_links

    # -- 4. Write backlinks into notes ---------------------------------------
    # Build per-note link sets from surviving links
    note_backlinks: dict[str, set[str]] = {name: set() for name in notes}

    for key in new_links:
        name_a, name_b = key.split("|")
        # Only add backlinks for links that are actively above threshold this run.
        # Decaying links (still above STRENGTH_MIN but below SIMILARITY_THRESHOLD)
        # keep their strength record but do NOT get new backlinks written —
        # remove existing ones so the note stays clean.
        if key in active_this_run:
            # Strip .md for cleaner [[Note Title]] links
            label_a = Path(name_a).stem
            label_b = Path(name_b).stem
            note_backlinks[name_a].add(label_b)
            note_backlinks[name_b].add(label_a)

    for filename, content in notes.items():
        updated = write_neural_section(content, note_backlinks[filename])
        if updated != content:
            file_path = VAULT_DIR / filename
            file_path.write_text(updated, encoding="utf-8")
            print(f"[write] Updated Neural Connections in {filename}")

    # -- 7. Save weights with LAST_RUN timestamp -----------------------------
    save_weights(weights)
    print("[done] neuron_engine complete.")


if __name__ == "__main__":
    main()
