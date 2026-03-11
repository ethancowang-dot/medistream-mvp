"""BioBERT NER Model — Fine-tuning for Medical Named Entity Recognition.

This module fine-tunes BioBERT (dmis-lab/biobert-v1.1) using PyTorch
for extracting medical entities from clinical notes:
- DISEASE: conditions, diagnoses
- MEDICATION: drugs, prescriptions
- PROCEDURE: surgeries, tests
- LAB_TEST: laboratory tests and results

This is the PyTorch/Transformers component for the resume.

Usage:
    # Train:
    python -m src.ml.ner_model --mode train --epochs 5

    # Evaluate:
    python -m src.ml.ner_model --mode eval
"""

import argparse
import json
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from src.config import get_settings

# Entity label scheme (BIO tagging)
LABEL_LIST = [
    "O",
    "B-DISEASE",
    "I-DISEASE",
    "B-MEDICATION",
    "I-MEDICATION",
    "B-PROCEDURE",
    "I-PROCEDURE",
    "B-LAB_TEST",
    "I-LAB_TEST",
]

LABEL2ID = {label: i for i, label in enumerate(LABEL_LIST)}
ID2LABEL = {i: label for i, label in enumerate(LABEL_LIST)}

MODEL_NAME = "dmis-lab/biobert-v1.1"
MODEL_SAVE_DIR = "models/biobert_ner"


class MedicalNERDataset(Dataset):
    """Dataset for medical NER training.

    Expects data in the format:
    [
        {
            "tokens": ["Patient", "has", "diabetes", "mellitus"],
            "labels": ["O", "O", "B-DISEASE", "I-DISEASE"]
        },
        ...
    ]
    """

    def __init__(self, data: list[dict], tokenizer, max_length: int = 128):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        tokens = item["tokens"]
        labels = item["labels"]

        # Tokenize with word-piece alignment
        encoding = self.tokenizer(
            tokens,
            is_split_into_words=True,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        # Align labels with word-piece tokens
        word_ids = encoding.word_ids()
        aligned_labels = []
        previous_word_idx = None

        for word_idx in word_ids:
            if word_idx is None:
                aligned_labels.append(-100)  # Ignore index for padding/special tokens
            elif word_idx != previous_word_idx:
                aligned_labels.append(LABEL2ID.get(labels[word_idx], 0))
            else:
                # For sub-word tokens, use I- tag if the word starts with B-
                label = labels[word_idx]
                if label.startswith("B-"):
                    aligned_labels.append(LABEL2ID.get("I-" + label[2:], 0))
                else:
                    aligned_labels.append(LABEL2ID.get(label, 0))
            previous_word_idx = word_idx

        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "labels": torch.tensor(aligned_labels, dtype=torch.long),
        }


# ── Lab test & procedure terms ──────────────────────────────────────────────
# Dynamically loads real clinical vocabulary from MIMIC-IV Demo when available;
# falls back to a curated static list otherwise.

_FALLBACK_LAB_TERMS = [
    "CBC", "complete blood count", "lipid panel", "hemoglobin A1c", "HbA1c",
    "basic metabolic panel", "BMP", "comprehensive metabolic panel", "CMP",
    "urinalysis", "thyroid stimulating hormone", "TSH", "PT/INR",
    "liver function tests", "LFTs", "kidney function panel", "eGFR",
    "ferritin", "iron studies", "vitamin D level", "coagulation panel",
    "blood culture", "urine culture", "C-reactive protein", "CRP",
    "erythrocyte sedimentation rate", "ESR", "troponin", "BNP",
    "fasting glucose", "blood glucose", "serum creatinine",
]

_FALLBACK_PROCEDURE_TERMS = [
    "electrocardiogram", "ECG", "EKG", "echocardiogram", "chest X-ray",
    "CT scan of the chest", "MRI of the lumbar spine", "colonoscopy",
    "upper endoscopy", "pulmonary function test", "spirometry",
    "stress test", "cardiac catheterization", "bone density scan",
    "mammography", "Pap smear", "skin biopsy", "lumbar puncture",
]


def _load_terms() -> tuple[list[str], list[str]]:
    """Load lab/procedure terms from MIMIC-IV Demo if available."""
    try:
        from src.data.ingest_mimic_demo import extract_frequent_lab_names, extract_procedure_terms
        labs = extract_frequent_lab_names(top_n=80)
        procs = extract_procedure_terms(max_terms=100)
        if labs and procs:
            # Merge with fallback to ensure coverage of common abbreviations
            lab_set = list(dict.fromkeys(labs + _FALLBACK_LAB_TERMS))
            proc_set = list(dict.fromkeys(procs + _FALLBACK_PROCEDURE_TERMS))
            return lab_set, proc_set
    except Exception:
        pass
    return _FALLBACK_LAB_TERMS, _FALLBACK_PROCEDURE_TERMS


# Lazy-loaded on first use
LAB_TEST_TERMS, PROCEDURE_TERMS = _load_terms()


def generate_training_data_from_synthea() -> list[dict]:
    """Generate NER training data from Synthea structured data.

    Improvements over v1:
    1. Conditions → DISEASE
    2. Medications → MEDICATION  (from DB)
    3. Encounter.description → PROCEDURE  (from DB)
    4. Curated LAB_TEST_TERMS → LAB_TEST
    5. Multi-entity boundary sentences → teaches model where one entity ends
       and another begins (the key fix for the Metformin/CBC confusion)

    Returns:
        List of training examples with tokens and BIO labels.
    """
    from src.data.models import Condition, Encounter, Medication
    from src.database import get_session_factory

    SessionFactory = get_session_factory()
    session = SessionFactory()

    training_data = []

    try:
        # ── 1. DISEASE from conditions ──────────────────────────────────────
        conditions = session.query(Condition.description).distinct().limit(200).all()
        condition_list = [d for (d,) in conditions if d]

        disease_templates = [
            "Patient was diagnosed with {e}",
            "History of {e} noted in chart",
            "Assessment reveals {e}",
            "Chief complaint related to {e}",
            "Known history of {e}",
            "Patient has {e} which is currently managed",
        ]
        for desc in condition_list:
            for tmpl in disease_templates:
                toks, lbls = _label_entity_in_sentence(tmpl.format(e=desc), desc, "DISEASE")
                if toks:
                    training_data.append({"tokens": toks, "labels": lbls})

        # ── 2. MEDICATION from medications ──────────────────────────────────
        medications = session.query(Medication.description).distinct().limit(200).all()
        med_list = [d for (d,) in medications if d]

        med_templates = [
            "Prescribed {e} for treatment",
            "Currently taking {e}",
            "Started on {e} therapy",
            "Patient is on {e}",
            "Continue {e} as directed",
            "Discontinue {e} due to side effects",
        ]
        for desc in med_list:
            for tmpl in med_templates:
                toks, lbls = _label_entity_in_sentence(tmpl.format(e=desc), desc, "MEDICATION")
                if toks:
                    training_data.append({"tokens": toks, "labels": lbls})

        # ── 3. PROCEDURE from encounter descriptions ─────────────────────────
        enc_descs = (
            session.query(Encounter.description)
            .filter(Encounter.description.isnot(None))
            .distinct()
            .limit(150)
            .all()
        )
        proc_list = [d for (d,) in enc_descs if d] + PROCEDURE_TERMS

        proc_templates = [
            "Patient underwent {e}",
            "{e} performed during this visit",
            "Ordered {e} for further evaluation",
            "Results of {e} reviewed with patient",
            "Scheduled for {e} next week",
        ]
        for desc in proc_list:
            for tmpl in proc_templates:
                toks, lbls = _label_entity_in_sentence(tmpl.format(e=desc), desc, "PROCEDURE")
                if toks:
                    training_data.append({"tokens": toks, "labels": lbls})

        # ── 4. LAB_TEST from curated terms ───────────────────────────────────
        lab_templates = [
            "{e} ordered today",
            "Results of {e} reviewed",
            "{e} within normal limits",
            "Abnormal {e} noted",
            "Repeat {e} in 3 months",
            "{e} pending",
        ]
        for lab in LAB_TEST_TERMS:
            for tmpl in lab_templates:
                toks, lbls = _label_entity_in_sentence(tmpl.format(e=lab), lab, "LAB_TEST")
                if toks:
                    training_data.append({"tokens": toks, "labels": lbls})

        # ── 5. BOUNDARY SENTENCES — the most important fix ──────────────────
        # These teach the model that entities end at punctuation/conjunctions
        boundary_data = _generate_boundary_sentences(
            condition_list[:50], med_list[:50]
        )
        training_data.extend(boundary_data)

        print(f"✅ Generated {len(training_data)} training examples "
              f"(diseases: {len(condition_list)*len(disease_templates)}, "
              f"medications: {len(med_list)*len(med_templates)}, "
              f"procedures: {len(proc_list)*len(proc_templates)}, "
              f"lab tests: {len(LAB_TEST_TERMS)*len(lab_templates)}, "
              f"boundary: {len(boundary_data)})")
        return training_data

    finally:
        session.close()


def _generate_boundary_sentences(
    conditions: list[str], medications: list[str]
) -> list[dict]:
    """Generate multi-entity sentences to teach the model entity BOUNDARIES.

    This is the key fix for confusing 'Metformin 500mg. CBC and lipid panel'
    as a single MEDICATION. The model needs to see many examples where:
    - A medication ends at a period
    - A lab test starts immediately after
    """
    import random
    random.seed(42)

    boundary_data = []

    # Cross-entity templates: MED + LAB_TEST in same sentence
    for med in medications[:30]:
        for lab in LAB_TEST_TERMS[:10]:
            pairs = [
                # The crucial pattern: med ends with period, lab starts next
                (
                    f"Prescribed {med}. {lab} ordered to monitor response.",
                    [(med, "MEDICATION"), (lab, "LAB_TEST")],
                ),
                (
                    f"Continue {med} and obtain {lab}.",
                    [(med, "MEDICATION"), (lab, "LAB_TEST")],
                ),
                (
                    f"Patient taking {med}; {lab} results pending.",
                    [(med, "MEDICATION"), (lab, "LAB_TEST")],
                ),
            ]
            for sentence, entities in pairs:
                toks, lbls = _label_multiple_entities(sentence, entities)
                if toks:
                    boundary_data.append({"tokens": toks, "labels": lbls})

    # DISEASE + LAB_TEST
    for cond in conditions[:20]:
        for lab in LAB_TEST_TERMS[:5]:
            sentence = f"Patient with {cond}. {lab} ordered for workup."
            toks, lbls = _label_multiple_entities(
                sentence, [(cond, "DISEASE"), (lab, "LAB_TEST")]
            )
            if toks:
                boundary_data.append({"tokens": toks, "labels": lbls})

    # DISEASE + MEDICATION + LAB_TEST (3-entity)
    for cond in conditions[:10]:
        for med in medications[:5]:
            lab = random.choice(LAB_TEST_TERMS)
            sentence = (
                f"Patient diagnosed with {cond}, started on {med}. "
                f"{lab} ordered for baseline."
            )
            toks, lbls = _label_multiple_entities(
                sentence,
                [(cond, "DISEASE"), (med, "MEDICATION"), (lab, "LAB_TEST")],
            )
            if toks:
                boundary_data.append({"tokens": toks, "labels": lbls})

    return boundary_data


def _label_multiple_entities(
    sentence: str, entities: list[tuple[str, str]]
) -> tuple[list[str], list[str]]:
    """Label multiple entities in one sentence using BIO scheme.

    Args:
        sentence: Full sentence.
        entities: List of (entity_text, entity_type) tuples, in order of
                  appearance in the sentence.
    """
    tokens = sentence.split()
    labels = ["O"] * len(tokens)
    lower_tokens = [t.lower().strip(".,;:") for t in tokens]

    for entity_text, entity_type in entities:
        entity_tokens = entity_text.split()
        lower_entity = [t.lower().strip(".,;:") for t in entity_tokens]
        elen = len(lower_entity)

        for i in range(len(lower_tokens) - elen + 1):
            if lower_tokens[i: i + elen] == lower_entity:
                # Only label if not already labeled (avoid overwrite)
                if all(labels[i + j] == "O" for j in range(elen)):
                    labels[i] = f"B-{entity_type}"
                    for j in range(1, elen):
                        labels[i + j] = f"I-{entity_type}"
                break

    return tokens, labels


def _label_entity_in_sentence(
    sentence: str, entity: str, entity_type: str
) -> tuple[list[str], list[str]]:
    """Label a single entity within a sentence using BIO scheme.

    Args:
        sentence: Full sentence.
        entity: Entity text to label.
        entity_type: Entity type (DISEASE, MEDICATION, etc.)

    Returns:
        Tuple of (tokens, labels).
    """
    tokens = sentence.split()
    labels = ["O"] * len(tokens)

    entity_tokens = entity.split()
    entity_len = len(entity_tokens)

    # Find entity position in tokens (case-insensitive)
    lower_tokens = [t.lower().strip(".,;:") for t in tokens]
    lower_entity = [t.lower().strip(".,;:") for t in entity_tokens]

    for i in range(len(lower_tokens) - entity_len + 1):
        if lower_tokens[i : i + entity_len] == lower_entity:
            labels[i] = f"B-{entity_type}"
            for j in range(1, entity_len):
                labels[i + j] = f"I-{entity_type}"
            break

    return tokens, labels


def train_ner_model(
    training_data: list[dict],
    epochs: int = 5,
    batch_size: int = 16,
    learning_rate: float = 5e-5,
) -> dict:
    """Fine-tune BioBERT for medical NER.

    Args:
        training_data: List of training examples.
        epochs: Number of training epochs.
        batch_size: Training batch size.
        learning_rate: Learning rate.

    Returns:
        Training metrics.
    """
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔧 Training on device: {device}")

    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABEL_LIST),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    model.to(device)

    # Create dataset and dataloader
    dataset = MedicalNERDataset(training_data, tokenizer)

    # Split 80/20 for train/eval
    train_size = int(0.8 * len(dataset))
    eval_size = len(dataset) - train_size
    train_dataset, eval_dataset = torch.utils.data.random_split(
        dataset, [train_size, eval_size]
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    eval_loader = DataLoader(eval_dataset, batch_size=batch_size)

    # Optimizer and scheduler
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )

    # Training loop
    best_eval_loss = float("inf")
    metrics = {"train_losses": [], "eval_losses": []}

    for epoch in range(epochs):
        model.train()
        total_train_loss = 0

        for batch in train_loader:
            optimizer.zero_grad()

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )

            loss = outputs.loss
            total_train_loss += loss.item()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

        avg_train_loss = total_train_loss / len(train_loader)
        metrics["train_losses"].append(avg_train_loss)

        # Evaluation
        model.eval()
        total_eval_loss = 0

        with torch.no_grad():
            for batch in eval_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                total_eval_loss += outputs.loss.item()

        avg_eval_loss = total_eval_loss / max(len(eval_loader), 1)
        metrics["eval_losses"].append(avg_eval_loss)

        print(
            f"  Epoch {epoch+1}/{epochs} | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Eval Loss: {avg_eval_loss:.4f}"
        )

        # Save best model
        if avg_eval_loss < best_eval_loss:
            best_eval_loss = avg_eval_loss
            save_path = Path(MODEL_SAVE_DIR)
            save_path.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(save_path)
            tokenizer.save_pretrained(save_path)
            print(f"  💾 Saved best model (eval_loss={avg_eval_loss:.4f})")

    metrics["best_eval_loss"] = best_eval_loss
    return metrics


def main():
    parser = argparse.ArgumentParser(description="BioBERT NER Training")
    parser.add_argument("--mode", choices=["train", "eval"], default="train")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)

    args = parser.parse_args()

    if args.mode == "train":
        print("🏥 BioBERT Medical NER Training")
        print("=" * 50)

        # Generate training data from Synthea
        print("\n📊 Generating training data from Synthea...")
        training_data = generate_training_data_from_synthea()

        if len(training_data) < 10:
            print("⚠️  Not enough training data. Using sample data for demo.")
            training_data = _get_sample_training_data()

        print(f"\n🏋️ Training with {len(training_data)} examples...")
        metrics = train_ner_model(
            training_data,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
        )

        print(f"\n✅ Training complete! Best eval loss: {metrics['best_eval_loss']:.4f}")


def _get_sample_training_data() -> list[dict]:
    """Fallback sample training data for demo purposes."""
    return [
        {
            "tokens": ["Patient", "diagnosed", "with", "Type", "2", "Diabetes", "Mellitus"],
            "labels": ["O", "O", "O", "B-DISEASE", "I-DISEASE", "I-DISEASE", "I-DISEASE"],
        },
        {
            "tokens": ["Prescribed", "Metformin", "500mg", "daily"],
            "labels": ["O", "B-MEDICATION", "O", "O"],
        },
        {
            "tokens": ["CBC", "and", "comprehensive", "metabolic", "panel", "ordered"],
            "labels": ["B-LAB_TEST", "O", "B-LAB_TEST", "I-LAB_TEST", "I-LAB_TEST", "O"],
        },
        {
            "tokens": ["Patient", "underwent", "coronary", "artery", "bypass", "grafting"],
            "labels": ["O", "O", "B-PROCEDURE", "I-PROCEDURE", "I-PROCEDURE", "I-PROCEDURE"],
        },
        {
            "tokens": ["History", "of", "essential", "hypertension", "managed", "with", "Lisinopril"],
            "labels": ["O", "O", "B-DISEASE", "I-DISEASE", "O", "O", "B-MEDICATION"],
        },
        {
            "tokens": ["Hemoglobin", "A1c", "test", "shows", "elevated", "levels"],
            "labels": ["B-LAB_TEST", "I-LAB_TEST", "I-LAB_TEST", "O", "O", "O"],
        },
        {
            "tokens": ["MRI", "of", "the", "lumbar", "spine", "performed"],
            "labels": ["B-PROCEDURE", "O", "O", "O", "O", "O"],
        },
        {
            "tokens": ["Started", "Atorvastatin", "for", "hyperlipidemia"],
            "labels": ["O", "B-MEDICATION", "O", "B-DISEASE"],
        },
        {
            "tokens": ["Echocardiogram", "reveals", "congestive", "heart", "failure"],
            "labels": ["B-PROCEDURE", "O", "B-DISEASE", "I-DISEASE", "I-DISEASE"],
        },
        {
            "tokens": ["Blood", "glucose", "level", "and", "lipid", "panel", "reviewed"],
            "labels": ["B-LAB_TEST", "I-LAB_TEST", "I-LAB_TEST", "O", "B-LAB_TEST", "I-LAB_TEST", "O"],
        },
    ]


if __name__ == "__main__":
    main()
