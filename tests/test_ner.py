"""Tests for NER model and inference."""

import pytest

from src.ml.ner_model import (
    LABEL_LIST,
    LABEL2ID,
    ID2LABEL,
    _label_entity_in_sentence,
    _get_sample_training_data,
)


class TestNERLabeling:
    """Test BIO label generation."""

    def test_label_single_word_entity(self):
        tokens, labels = _label_entity_in_sentence(
            "Prescribed Metformin for treatment", "Metformin", "MEDICATION"
        )
        assert tokens == ["Prescribed", "Metformin", "for", "treatment"]
        assert labels == ["O", "B-MEDICATION", "O", "O"]

    def test_label_multi_word_entity(self):
        tokens, labels = _label_entity_in_sentence(
            "Patient has Type 2 Diabetes Mellitus",
            "Type 2 Diabetes Mellitus",
            "DISEASE",
        )
        assert labels[2] == "B-DISEASE"
        assert labels[3] == "I-DISEASE"
        assert labels[4] == "I-DISEASE"
        assert labels[5] == "I-DISEASE"

    def test_label_no_match(self):
        tokens, labels = _label_entity_in_sentence(
            "Patient is healthy", "Diabetes", "DISEASE"
        )
        assert all(l == "O" for l in labels)


class TestLabelScheme:
    """Test label scheme consistency."""

    def test_label_list_has_all_types(self):
        assert "O" in LABEL_LIST
        assert "B-DISEASE" in LABEL_LIST
        assert "B-MEDICATION" in LABEL_LIST
        assert "B-PROCEDURE" in LABEL_LIST
        assert "B-LAB_TEST" in LABEL_LIST

    def test_label2id_id2label_consistency(self):
        for label, idx in LABEL2ID.items():
            assert ID2LABEL[idx] == label

    def test_sample_training_data_format(self):
        data = _get_sample_training_data()
        assert len(data) > 0
        for item in data:
            assert "tokens" in item
            assert "labels" in item
            assert len(item["tokens"]) == len(item["labels"])
            for label in item["labels"]:
                assert label in LABEL_LIST
