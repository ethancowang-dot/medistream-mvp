"""Download and prepare Synthea synthetic patient data.

Synthea generates realistic (but synthetic) patient medical records.
This script downloads pre-generated CSV data or generates new data using Synthea CLI.

Usage:
    python -m src.data.generate_synthea_data --num-patients 100 --output-dir data/synthea_output
"""

import argparse
import csv
import io
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import httpx

# Pre-generated Synthea sample data URLs
SYNTHEA_SAMPLE_URLS = {
    "small": "https://synthetichealth.github.io/synthea-sample-data/downloads/latest/synthea_sample_data_csv_latest.zip",
}

REQUIRED_FILES = [
    "patients.csv",
    "encounters.csv",
    "conditions.csv",
    "medications.csv",
    "observations.csv",
    "procedures.csv",
    "claims.csv",
    "claims_transactions.csv",
]


def download_sample_data(output_dir: str) -> Path:
    """Download pre-generated Synthea sample data (CSV format).

    Args:
        output_dir: Directory to save downloaded data.

    Returns:
        Path to the output directory containing CSV files.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Check if data already exists
    existing = [f for f in REQUIRED_FILES if (output_path / f).exists()]
    if len(existing) >= 4:
        print(f"✅ Found {len(existing)} existing Synthea files in {output_path}")
        return output_path

    print("📥 Downloading Synthea sample data...")
    url = SYNTHEA_SAMPLE_URLS["small"]

    with httpx.Client(timeout=120, follow_redirects=True) as client:
        response = client.get(url)
        response.raise_for_status()

    print("📦 Extracting ZIP file...")
    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        # Find CSV files in the zip (may be in subdirectories)
        csv_files = [f for f in zf.namelist() if f.endswith(".csv")]

        for csv_file in csv_files:
            filename = os.path.basename(csv_file)
            if filename in REQUIRED_FILES:
                # Extract to output directory with flat structure
                data = zf.read(csv_file)
                (output_path / filename).write_bytes(data)
                print(f"  ✅ Extracted: {filename}")

    print(f"\n✅ Synthea data ready in {output_path}")
    return output_path


def generate_with_synthea_jar(num_patients: int, output_dir: str, state: str = "Massachusetts"):
    """Generate custom synthetic data using Synthea JAR (requires Java).

    This provides more control over population size and demographics.

    Args:
        num_patients: Number of synthetic patients to generate.
        output_dir: Output directory for generated CSV files.
        state: US state for patient demographics.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    jar_path = Path("tools/synthea-with-dependencies.jar")

    if not jar_path.exists():
        print("📥 Downloading Synthea JAR...")
        jar_path.parent.mkdir(parents=True, exist_ok=True)
        url = "https://github.com/synthetichealth/synthea/releases/download/master-branch-latest/synthea-with-dependencies.jar"
        with httpx.Client(timeout=300, follow_redirects=True) as client:
            response = client.get(url)
            response.raise_for_status()
            jar_path.write_bytes(response.content)
        print("✅ Synthea JAR downloaded")

    print(f"🏥 Generating {num_patients} synthetic patients in {state}...")
    cmd = [
        "java",
        "-jar",
        str(jar_path),
        "-p",
        str(num_patients),
        "-s",
        "42",  # Seed for reproducibility
        "--exporter.csv.export",
        "true",
        "--exporter.fhir.export",
        "false",
        "--exporter.baseDirectory",
        str(output_path),
        state,
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"❌ Synthea generation failed: {result.stderr}")
        sys.exit(1)

    # Move CSV files from nested output/csv to flat directory
    csv_dir = output_path / "csv"
    if csv_dir.exists():
        for f in csv_dir.glob("*.csv"):
            f.rename(output_path / f.name)
        csv_dir.rmdir()

    print(f"✅ Generated {num_patients} patients in {output_path}")


def validate_data(data_dir: str) -> dict:
    """Validate downloaded/generated data and print summary.

    Args:
        data_dir: Path to directory containing CSV files.

    Returns:
        Dictionary with file names and row counts.
    """
    data_path = Path(data_dir)
    summary = {}

    print("\n📊 Data Summary:")
    print("-" * 50)

    for filename in REQUIRED_FILES:
        filepath = data_path / filename
        if filepath.exists():
            with open(filepath, "r") as f:
                reader = csv.reader(f)
                headers = next(reader, None)
                row_count = sum(1 for _ in reader)
                summary[filename] = {
                    "rows": row_count,
                    "columns": len(headers) if headers else 0,
                }
                print(f"  {filename:30s} | {row_count:>8,} rows | {len(headers):>3} cols")
        else:
            print(f"  {filename:30s} | ❌ MISSING")
            summary[filename] = {"rows": 0, "columns": 0}

    print("-" * 50)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Download or generate Synthea synthetic data")
    parser.add_argument(
        "--output-dir",
        default="data/synthea_output",
        help="Output directory for CSV files",
    )
    parser.add_argument(
        "--num-patients",
        type=int,
        default=0,
        help="Number of patients to generate (0 = download pre-made sample)",
    )
    parser.add_argument(
        "--state",
        default="Massachusetts",
        help="US state for generated patients",
    )

    args = parser.parse_args()

    if args.num_patients > 0:
        generate_with_synthea_jar(args.num_patients, args.output_dir, args.state)
    else:
        download_sample_data(args.output_dir)

    validate_data(args.output_dir)


if __name__ == "__main__":
    main()
