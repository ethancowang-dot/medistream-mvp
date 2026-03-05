"""Tests for data ingestion pipeline."""

import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.data.generate_synthea_data import validate_data, REQUIRED_FILES


class TestSyntheaDataValidation:
    """Test Synthea data validation."""

    def test_validate_data_with_missing_dir(self, tmp_path):
        """validate_data should handle missing files gracefully."""
        result = validate_data(str(tmp_path))
        assert isinstance(result, dict)
        for filename in REQUIRED_FILES:
            assert result[filename]["rows"] == 0

    def test_validate_data_with_csv_files(self, tmp_path):
        """validate_data should count rows in CSV files."""
        # Create a test CSV
        csv_file = tmp_path / "patients.csv"
        csv_file.write_text("Id,BIRTHDATE,FIRST,LAST,GENDER\n1,2000-01-01,John,Doe,M\n2,1990-05-15,Jane,Smith,F\n")

        result = validate_data(str(tmp_path))
        assert result["patients.csv"]["rows"] == 2
        assert result["patients.csv"]["columns"] == 5


class TestDataParsing:
    """Test data parsing utilities."""

    def test_parse_date_valid(self):
        from src.data.ingest_to_postgres import parse_date

        result = parse_date("2024-01-15")
        assert result is not None
        assert result.year == 2024
        assert result.month == 1
        assert result.day == 15

    def test_parse_date_none(self):
        from src.data.ingest_to_postgres import parse_date

        assert parse_date(None) is None
        assert parse_date("") is None

    def test_safe_float(self):
        from src.data.ingest_to_postgres import safe_float

        assert safe_float("123.45") == 123.45
        assert safe_float(None) == 0.0
        assert safe_float("not_a_number") == 0.0

    def test_safe_str(self):
        from src.data.ingest_to_postgres import safe_str

        assert safe_str("hello") == "hello"
        assert safe_str(None) is None
        assert safe_str(123) == "123"
