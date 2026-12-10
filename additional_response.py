"""Run an additional public nonlinear structural response sweep."""
import sys
from pathlib import Path
import hf_response as worker

# Use the unchanged verified response solver and completeness audit.
worker.INPUT=Path(__file__).resolve().parent/"additional_response_inputs.csv"
worker.INPUT_SHA="04fb04738fb88e8b8c9a79038cc13663e8d3b626329ad9085cc93b3aa859fb60"
worker.N=1408
worker.SHARDS=32

if __name__=="__main__":
    sys.exit(worker.main())
