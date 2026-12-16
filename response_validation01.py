"""Run an additional public nonlinear structural response sweep."""
import sys
from pathlib import Path
import hf_response as worker

# Use the unchanged verified response solver and completeness audit.
worker.INPUT=Path(__file__).resolve().parent/"response_validation01_inputs.csv"
worker.INPUT_SHA="1c4d5120f0b45a7d35c675a8605f87317f7f445e7c4048a4c872a5b4ca275c5b"
worker.N=2112
worker.SHARDS=48

if __name__=="__main__":
    sys.exit(worker.main())
