"""Evaluate public reduced-order responses on additional spectral acceleration nodes."""
import argparse,json,importlib.metadata as md,re,sys
from pathlib import Path
import run as base
import hf_response as hf
import paired_response as paired
ROOT=Path(__file__).resolve().parent
INPUT=ROOT/"refinement_levels.json"
INPUT_SHA="e61098c9fc2c56826b0a2dffc9e04595be6e5253bd03d7466a366f67bd365480"
N=3168;SHARDS=16
require=hf.require
def plan():
    require(hf.sha(INPUT)==INPUT_SHA,"input hash mismatch")
    levels=json.loads(INPUT.read_text())
    require(len(levels)==72 and all(.01<x<.45 for x in levels) and all(x<y for x,y in zip(levels,levels[1:])),"levels")
    rows=[dict(id=920000+j*72+k,record_index=j,Sa_g=x,fidelity="LF") for j in range(44) for k,x in enumerate(levels)]
    require(len(rows)==N and len({r["id"] for r in rows})==N,"count")
    return rows
def assigned(rows,shard):
    return rows[:1] if shard==-1 else [r for i,r in enumerate(rows[1:]) if i%SHARDS==shard]
def worker(a,rows):
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    work=out.parent/"scratch";work.mkdir()
    cache=work/"models"
    paired.lf_source(cache,work)
    solver,actual=hf.solver_info()
    records=base.load_records()
    result=dict(shard=a.shard,input_sha256=INPUT_SHA,solver_sha256=actual,data_sha256=base.DATA_SHA,lf_model_sha256=paired.LF_SHA,package_versions={k:md.version(k) for k in ("numpy","scipy","h5py","hdf5plugin","fema-p695")},rows=[])
    for spec in assigned(rows,a.shard):
        r=base.solve_one(spec,records,cache,work,solver)
        result["rows"].append(r);hf.write(out/"responses.json",result)
        print("case",r["id"],r["status"],r.get("solver_wall_s"),flush=True)
        if r["status"]=="OK":paired.valid(r,"LF")
    return int(any(r["status"]!="OK" for r in result["rows"]))
def audit(a,rows):
    expected={r["id"]:r for r in rows};found={};shards=set();pkgs=set();records={};hashes=set()
    for path in sorted(a.audit.rglob("responses.json")):
        s=json.loads(path.read_text());j=s["shard"]
        require(j in range(-1,SHARDS) and j not in shards,"shard")
        shards.add(j);pkgs.add(json.dumps(s["package_versions"],sort_keys=True))
        require((s["input_sha256"],s["solver_sha256"],s["data_sha256"],s["lf_model_sha256"])==(INPUT_SHA,base.SOLVER_SHA,base.DATA_SHA,paired.LF_SHA),"provenance")
        allowed={r["id"] for r in assigned(rows,j)}
        for r in s["rows"]:
            i=r["id"]
            require(i in allowed and i not in found and r["fidelity"]=="LF","unexpected or duplicate response")
            require(r["record_index"]==expected[i]["record_index"] and r["Sa_g"]==expected[i]["Sa_g"],"input mismatch")
            found[i]=r
            if r["status"]!="OK":continue
            paired.valid(r,"LF")
            idx=r["record_index"];meta=(r["record_id"],r["component"],r["normalized_sha256"])
            require(records.setdefault(idx,meta)==meta and re.fullmatch("[0-9a-f]{64}",r["normalized_sha256"]),"record identity")
            h=r["input_sha256"]
            require(re.fullmatch("[0-9a-f]{64}",h) and h not in hashes,"duplicate or invalid input hash")
            hashes.add(h)
    missing=sorted(set(expected)-set(found));failed=sorted(i for i,r in found.items() if r["status"]!="OK")
    ok=not missing and not failed and len(hashes)==N and len(records)==44 and shards==set(range(-1,SHARDS)) and len(pkgs)==1
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    summary=dict(expected=N,received=len(found),valid=len(found)-len(failed),missing=missing,failed=failed,shards=sorted(shards),record_count=len(records),pass_audit=ok,input_sha256=INPUT_SHA,solver_sha256=base.SOLVER_SHA,data_sha256=base.DATA_SHA,lf_model_sha256=paired.LF_SHA,solver_sum_s=sum(r.get("solver_wall_s",0.) for r in found.values() if r["status"]=="OK"))
    hf.write(out/"summary.json",summary);hf.write(out/"response_rows.json",dict(rows=[found[i] for i in sorted(found)]))
    print(json.dumps(summary),flush=True);return int(not ok)
def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--check-plan",action="store_true");g.add_argument("--shard",type=int,choices=range(-1,SHARDS));g.add_argument("--audit",type=Path)
    p.add_argument("--out",type=Path,default=Path("results"));a=p.parse_args();rows=plan()
    if a.check_plan:
        ids=[r["id"] for j in range(-1,SHARDS) for r in assigned(rows,j)];require(len(ids)==len(set(ids))==N,"partition")
        print(json.dumps(dict(count=N,preflight=1,shards=[len(assigned(rows,j)) for j in range(SHARDS)],input_sha256=INPUT_SHA)));return 0
    return audit(a,rows) if a.audit is not None else worker(a,rows)
if __name__=="__main__":sys.exit(main())
