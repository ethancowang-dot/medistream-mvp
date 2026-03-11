"""Ingest MIMIC-IV Demo data for NER training enrichment.

Downloads and parses the freely available MIMIC-IV Clinical Database Demo
(100 patients, no credentials required) to extract real clinical terminology:
- Lab test names from d_labitems.csv (1,622 unique tests)
- Procedure descriptions from d_icd_procedures.csv (85K+ entries)

This enriches BioBERT NER training with real-world medical vocabulary
instead of curated static lists.

Usage:
    python -m src.data.ingest_mimic_demo
"""

import csv
from pathlib import Path

MIMIC_DIR = Path("data/mimic_iv_demo")


def extract_lab_terms(max_terms: int = 200) -> list[str]:
    """Extract unique lab test names from MIMIC-IV d_labitems.csv.

    Returns:
        List of lab test names (e.g., 'Troponin T', 'Hemoglobin', 'Creatinine').
    """
    lab_file = MIMIC_DIR / "d_labitems.csv"
    if not lab_file.exists():
        print(f"⚠️  {lab_file} not found. Run download first.")
        return []

    terms = set()
    with open(lab_file, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = row.get("label", "").strip()
            if label and len(label) > 2 and len(label) < 60:
                terms.add(label)

    # Sort by length (shorter = more common abbreviations first)
    sorted_terms = sorted(terms, key=len)[:max_terms]
    print(f"✅ Extracted {len(sorted_terms)} lab test terms from MIMIC-IV")
    return sorted_terms


def extract_procedure_terms(max_terms: int = 150) -> list[str]:
    """Extract procedure descriptions from MIMIC-IV d_icd_procedures.csv.

    Filters to keep only clinically meaningful, reasonably-lengthed descriptions.

    Returns:
        List of procedure names (e.g., 'Coronary arteriography', 'Hemodialysis').
    """
    proc_file = MIMIC_DIR / "d_icd_procedures.csv"
    if not proc_file.exists():
        print(f"⚠️  {proc_file} not found. Run download first.")
        return []

    terms = set()
    with open(proc_file, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            title = row.get("long_title", "").strip()
            # Filter: keep descriptions that are 3-8 words (NER-friendly length)
            word_count = len(title.split())
            if title and 2 <= word_count <= 8 and len(title) < 80:
                # Skip overly generic entries
                if not any(skip in title.lower() for skip in [
                    "other", "unspecified", "not elsewhere", "without mention",
                ]):
                    terms.add(title)

    sorted_terms = sorted(terms, key=len)[:max_terms]
    print(f"✅ Extracted {len(sorted_terms)} procedure terms from MIMIC-IV")
    return sorted_terms


def extract_frequent_lab_names(top_n: int = 50) -> list[str]:
    """Extract the most frequently ordered lab tests from labevents.csv.

    Uses actual frequency counts to identify the most common labs,
    then maps itemid → label via d_labitems.csv.

    Returns:
        List of the most commonly ordered lab test names.
    """
    lab_file = MIMIC_DIR / "d_labitems.csv"
    events_file = MIMIC_DIR / "labevents.csv"

    if not lab_file.exists() or not events_file.exists():
        return []

    # Build itemid → label mapping
    id_to_label = {}
    with open(lab_file, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            id_to_label[row["itemid"]] = row["label"]

    # Count frequency of each itemid in labevents
    freq: dict[str, int] = {}
    with open(events_file, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            item_id = row.get("itemid", "")
            freq[item_id] = freq.get(item_id, 0) + 1

    # Sort by frequency, map to labels
    top_items = sorted(freq.items(), key=lambda x: x[1], reverse=True)[:top_n]
    top_labels = []
    for item_id, count in top_items:
        label = id_to_label.get(item_id)
        if label and len(label) > 2:
            top_labels.append(label)

    print(f"✅ Top {len(top_labels)} most frequently ordered labs from MIMIC-IV")
    return top_labels


def get_all_mimic_terms() -> dict[str, list[str]]:
    """Get all MIMIC-IV terms organized by category.

    Returns:
        Dict with 'lab_tests' and 'procedures' keys.
    """
    return {
        "lab_tests": extract_frequent_lab_names(top_n=80),
        "procedures": extract_procedure_terms(max_terms=100),
        "all_lab_terms": extract_lab_terms(max_terms=200),
    }


if __name__ == "__main__":
    print("🏥 MIMIC-IV Demo Data Extraction")
    print("=" * 50)

    terms = get_all_mimic_terms()

    print(f"\n📋 Lab tests (frequent): {len(terms['lab_tests'])}")
    for t in terms["lab_tests"][:10]:
        print(f"   • {t}")

    print(f"\n🔧 Procedures: {len(terms['procedures'])}")
    for t in terms["procedures"][:10]:
        print(f"   • {t}")

    print(f"\n🧪 All lab terms: {len(terms['all_lab_terms'])}")

    total = len(terms["lab_tests"]) + len(terms["procedures"])
    print(f"\n✅ Total real-world terms extracted: {total}")
    print("   These will replace the static LAB_TEST_TERMS and PROCEDURE_TERMS in ner_model.py")
