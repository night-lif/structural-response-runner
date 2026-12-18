"""Public response worker for an anonymous, one- or two-coordinate HF batch."""
import argparse
import csv
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path

import hf_response as hf
import paired_response as paired
import run as base

INPUT = Path(__file__).resolve().parent / "response_adaptive_inputs.csv"
PROVENANCE = ("solver_sha256", "data_sha256", "hf_model_sha256", "lf_model_sha256")


def plan():
    with INPUT.open(newline="") as file:
        reader = csv.DictReader(file)
        hf.require(reader.fieldnames == ["id", "record_index", "Sa_g", "fidelity"], "schema")
        rows = [{"id": int(row["id"]), "record_index": int(row["record_index"]),
                 "Sa_g": float(row["Sa_g"]), "fidelity": row["fidelity"]} for row in reader]
    hf.require(1 <= len(rows) <= 6, "expected one to six anonymous requests")
    hf.require(len({row["id"] for row in rows}) == len(rows), "duplicate id")
    hf.require(len({(row["record_index"], row["Sa_g"]) for row in rows}) == len(rows), "duplicate coordinate")
    hf.require(all(row["fidelity"] == "HF" and 0 <= row["record_index"] < 44
                   and 0.01 <= row["Sa_g"] <= 0.45 for row in rows), "invalid input")
    return rows, hashlib.sha256(INPUT.read_bytes()).hexdigest()


def solve(row, plan_sha, out):
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    work = out.parent / "scratch"
    work.mkdir()
    model = work / "hf_models"
    hf.public_model(model)
    solver, solver_sha = hf.solver_info()
    records = base.load_records()
    result = {
        "input_sha256": plan_sha, "solver_sha256": solver_sha,
        "data_sha256": base.DATA_SHA, "hf_model_sha256": hf.MODEL_SHA,
        "lf_model_sha256": paired.LF_SHA,
        "package_versions": {name: metadata.version(name) for name in
                             ("numpy", "scipy", "h5py", "hdf5plugin", "fema-p695")},
    }
    response = hf.solve({key: value for key, value in row.items() if key != "fidelity"},
                        records, model, work, solver)
    response.pop("solver_log_tail", None)
    if response["status"] == "OK":
        paired.valid(response, "HF")
    result["rows"] = [response]
    hf.write(out / "responses.json", result)
    print("case", row["id"], response["status"], flush=True)
    return int(response["status"] != "OK")


def audit(rows, plan_sha, root, out):
    expected = {row["id"]: row for row in rows}
    received = {}
    versions = set()
    provenance = (base.SOLVER_SHA, base.DATA_SHA, hf.MODEL_SHA, paired.LF_SHA)
    for path in sorted(root.rglob("responses.json")):
        part = json.loads(path.read_text())
        hf.require(part["input_sha256"] == plan_sha, "plan SHA")
        hf.require(tuple(part[key] for key in PROVENANCE) == provenance, "provenance")
        versions.add(json.dumps(part["package_versions"], sort_keys=True))
        hf.require(len(part["rows"]) == 1, "one response per job")
        row = part["rows"][0]
        identity = row["id"]
        hf.require(identity in expected and identity not in received, "unexpected response")
        hf.require(all(row[key] == expected[identity][key] for key in ("record_index", "Sa_g", "fidelity")), "input mismatch")
        if row["status"] == "OK":
            paired.valid(row, "HF")
        received[identity] = row
    missing = sorted(set(expected) - set(received))
    failed = sorted(identity for identity, row in received.items() if row["status"] != "OK")
    passed = not missing and not failed and len(versions) == 1
    summary = {
        "expected": len(expected), "received": len(received), "missing": missing,
        "failed": failed, "pass_audit": passed, "input_sha256": plan_sha,
        **dict(zip(PROVENANCE, provenance)),
        "valid_by_fidelity": {"HF": sum(row["status"] == "OK" for row in received.values()), "LF": 0},
        "solver_sum_s": {"HF": sum(row.get("solver_wall_s", 0) for row in received.values() if row["status"] == "OK"), "LF": 0},
    }
    out.mkdir(parents=True, exist_ok=False)
    hf.write(out / "summary.json", summary)
    hf.write(out / "response_rows.json", {"rows": [received[identity] for identity in sorted(received)]})
    print(json.dumps(summary), flush=True)
    return int(not passed)


def main():
    parser = argparse.ArgumentParser()
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--check-plan", action="store_true")
    operation.add_argument("--id", type=int)
    operation.add_argument("--audit", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    rows, sha = plan()
    if args.check_plan:
        print(json.dumps({"ids": [row["id"] for row in rows], "input_sha256": sha}))
        return 0
    if args.audit is not None:
        return audit(rows, sha, args.audit, args.out)
    return solve(next(row for row in rows if row["id"] == args.id), sha, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
