"""NER Inference — Extract medical entities from clinical text.

Uses the fine-tuned BioBERT model or falls back to Hugging Face pipeline.
"""

from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

from src.ml.ner_model import ID2LABEL, LABEL2ID, MODEL_NAME, MODEL_SAVE_DIR


def load_ner_pipeline():
    """Load the NER pipeline.

    Tries to load the fine-tuned model first, falls back to base BioBERT.

    Returns:
        A HuggingFace NER pipeline.
    """
    model_path = Path(MODEL_SAVE_DIR)

    if model_path.exists() and (model_path / "config.json").exists():
        print("📦 Loading fine-tuned BioBERT NER model...")
        tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        model = AutoModelForTokenClassification.from_pretrained(str(model_path))
    else:
        print("⚠️  Fine-tuned model not found, using base BioBERT with random NER head...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForTokenClassification.from_pretrained(
            MODEL_NAME,
            num_labels=len(LABEL2ID),
            id2label=ID2LABEL,
            label2id=LABEL2ID,
        )

    device = 0 if torch.cuda.is_available() else (-1 if not torch.backends.mps.is_available() else "mps")
    # For MPS, fall back to CPU for pipeline (MPS pipeline support varies)
    if device == "mps":
        device = -1

    return pipeline(
        "ner",
        model=model,
        tokenizer=tokenizer,
        device=device,
        aggregation_strategy="simple",
    )


# Singleton pipeline instance
_ner_pipeline = None


def get_ner_pipeline():
    """Get or create the NER pipeline singleton."""
    global _ner_pipeline
    if _ner_pipeline is None:
        _ner_pipeline = load_ner_pipeline()
    return _ner_pipeline


def extract_entities(text: str) -> list[dict]:
    """Extract medical entities from clinical text.

    Args:
        text: Clinical note or medical text.

    Returns:
        List of extracted entities with type, text, and confidence.
    """
    pipe = get_ner_pipeline()

    # Process text in chunks if too long
    max_length = 512
    if len(text) > max_length * 4:  # Rough character limit
        chunks = [text[i : i + max_length * 4] for i in range(0, len(text), max_length * 4)]
    else:
        chunks = [text]

    all_entities = []
    for chunk in chunks:
        try:
            results = pipe(chunk)
            for entity in results:
                all_entities.append(
                    {
                        "type": entity["entity_group"],
                        "text": entity["word"],
                        "confidence": round(float(entity["score"]), 4),
                        "start": entity["start"],
                        "end": entity["end"],
                    }
                )
        except Exception as e:
            print(f"⚠️  NER extraction error: {e}")
            continue

    # Deduplicate entities
    seen = set()
    unique_entities = []
    for entity in all_entities:
        key = (entity["type"], entity["text"].lower())
        if key not in seen:
            seen.add(key)
            unique_entities.append(entity)

    return unique_entities


def extract_entities_summary(text: str) -> dict:
    """Extract and categorize entities from clinical text.

    Args:
        text: Clinical note or medical text.

    Returns:
        Dict with categorized entities.
    """
    entities = extract_entities(text)

    summary = {
        "diseases": [],
        "medications": [],
        "procedures": [],
        "lab_tests": [],
        "total_entities": len(entities),
    }

    for entity in entities:
        entry = {"text": entity["text"], "confidence": entity["confidence"]}
        entity_type = entity["type"].upper()

        if "DISEASE" in entity_type:
            summary["diseases"].append(entry)
        elif "MEDICATION" in entity_type:
            summary["medications"].append(entry)
        elif "PROCEDURE" in entity_type:
            summary["procedures"].append(entry)
        elif "LAB" in entity_type:
            summary["lab_tests"].append(entry)

    return summary
