"""Evaluate matched public finite-element and reduced-order structural responses."""
import argparse,csv,hashlib,importlib.metadata as md,json,math,os,platform,re,shutil,sys
from pathlib import Path
import numpy as np
import run as base
import hf_response as hf
ROOT=Path(__file__).resolve().parent
INPUT=ROOT/"structural_bulk_inputs.csv"
INPUT_SHA="13cef39fbef19637cfb5bf8c19f86f7dd4e15fde17ddfd04c04ff32f97135969"
LF_SHA="3c22393509d8f8a5a4aeabeb78d03f00df9290453fa70ca03c8d6cd38c62337f"
N=804;PAIRS=160;SHARDS=16;TOTAL=N+PAIRS
require=hf.require
def plan():
    require(hf.sha(INPUT)==INPUT_SHA,"input hash mismatch")
    with INPUT.open(newline="") as f:
        rd=csv.DictReader(f);require(rd.fieldnames==["id","record_index","Sa_g","fidelity"],"input schema")
        rows=[dict(id=int(r["id"]),record_index=int(r["record_index"]),Sa_g=float(r["Sa_g"]),arms=r["fidelity"]) for r in rd]
    require(len(rows)==N and len({r["id"] for r in rows})==N and len({(r["record_index"],r["Sa_g"]) for r in rows})==N,"input count or duplicates")
    require(all(0<=r["record_index"]<44 and .01<r["Sa_g"]<.45 for r in rows),"input domain")
    require(rows[0]["arms"]=="BOTH" and all(r["arms"] in ("BOTH","LF") for r in rows) and sum(r["arms"]=="BOTH" for r in rows)==PAIRS,"arm design")
    return rows
def assigned(rows,shard):
    return rows[:1] if shard==-1 else [r for i,r in enumerate(rows[1:]) if i%SHARDS==shard]
def lf_source(cache,work):
    cache.mkdir(parents=True,exist_ok=True)
    for name,expected in base.BLOBS.items():
        p=ROOT/"public_model"/("LICENSE" if name=="LICENSE" else "model2/"+name)
        data=p.read_bytes();require(base.blobsha(data)==expected,"LF source hash "+name)
        (cache/name).write_bytes(data)
    check=work/"lf_check";check.mkdir()
    actual=base.materialize(cache,check);require(actual==LF_SHA,"adapted LF model hash")
    shutil.rmtree(check)
def valid(r,arm):
    require(r["status"]=="OK" and r["fidelity"]==arm and r["returncode"]==0,"solver failed")
    require(r["adapted_model_sha256"]==(hf.MODEL_SHA if arm=="HF" else LF_SHA),"adapted model hash")
    s=r["solver_status"]
    require(int(s["code"])==0 and int(s["steps"])==2500 and abs(float(s["time"])-25)<=1e-6,"incomplete solve")
    topo=(234,268) if arm=="HF" else (10,45)
    t1=2.2741635093053527 if arm=="HF" else 2.2743291963144108
    require((int(s["nodes"]),int(s["elements"]))==topo and abs(float(s["period1"])-t1)<=1e-8,"topology or period")
    q=np.asarray(r["prefix_floor_maxima"])
    require(q.shape==(25,9) and np.isfinite(q).all() and np.all(q>=0) and np.all(np.diff(q,axis=0)>=0),"response")
    require(abs(r["check_sa_g"]-r["Sa_g"])<=1e-10 and math.isfinite(r["solver_wall_s"]) and r["solver_wall_s"]>=0,"scale or time")
def worker(a,rows):
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    work=out.parent/"scratch";work.mkdir()
    hc=work/"hf_models";lc=work/"lf_models"
    hf.public_model(hc);lf_source(lc,work)
    solver,actual=hf.solver_info();records=base.load_records()
    cpu=next((s.split(":",1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines() if s.startswith("model name")),"unknown")
    result=dict(shard=a.shard,input_sha256=INPUT_SHA,solver_sha256=actual,data_sha256=base.DATA_SHA,hf_model_sha256=hf.MODEL_SHA,lf_model_sha256=LF_SHA,cpu=cpu,python=sys.version,package_versions={k:md.version(k) for k in ("numpy","scipy","h5py","hdf5plugin","fema-p695")},rows=[])
    for spec in assigned(rows,a.shard):
        spec=dict(spec)
        arms=spec.pop("arms")
        l=base.solve_one(dict(**spec,fidelity="LF"),records,lc,work,solver)
        result["rows"].append(l);hf.write(out/"responses.json",result)
        print("case",l["id"],"LF",l["status"],flush=True)
        if l["status"]=="OK":valid(l,"LF")
        if arms=="LF":continue
        h=hf.solve(spec,records,hc,work,solver)
        result["rows"].append(h);hf.write(out/"responses.json",result)
        print("case",h["id"],"HF",h["status"],flush=True)
        if l["status"]=="OK" and h["status"]=="OK":
            valid(l,"LF");valid(h,"HF");require(l["input_sha256"]==h["input_sha256"] and l["normalized_sha256"]==h["normalized_sha256"],"pair mismatch")
    return int(any(r["status"]!="OK" for r in result["rows"]))
def audit(a,rows):
    expected={r["id"]:r for r in rows};found={};shards=set();pkgs=set();records={}
    for path in sorted(a.audit.rglob("responses.json")):
        s=json.loads(path.read_text());j=s["shard"];require(j in range(-1,SHARDS) and j not in shards,"shard")
        shards.add(j);pkgs.add(json.dumps(s["package_versions"],sort_keys=True))
        require((s["input_sha256"],s["solver_sha256"],s["data_sha256"],s["hf_model_sha256"],s["lf_model_sha256"])==(INPUT_SHA,base.SOLVER_SHA,base.DATA_SHA,hf.MODEL_SHA,LF_SHA),"provenance")
        allowed={x["id"] for x in assigned(rows,j)}
        for r in s["rows"]:
            i=r["id"];arm=r["fidelity"];key=(i,arm)
            require(i in allowed and (arm=="LF" or (arm=="HF" and expected[i]["arms"]=="BOTH")) and key not in found,"unexpected or duplicate response")
            require(r["record_index"]==expected[i]["record_index"] and r["Sa_g"]==expected[i]["Sa_g"],"input mismatch");found[key]=r
            if r["status"]!="OK":continue
            valid(r,arm);idx=r["record_index"];meta=(r["record_id"],r["component"],r["normalized_sha256"])
            require(records.setdefault(idx,meta)==meta and re.fullmatch("[0-9a-f]{64}",r["input_sha256"]) and re.fullmatch("[0-9a-f]{64}",r["normalized_sha256"]),"record identity")
    keys={(i,"LF") for i in expected}|{(i,"HF") for i in expected if expected[i]["arms"]=="BOTH"}
    missing=sorted(keys-set(found));failed=sorted(k for k,r in found.items() if r["status"]!="OK");matched=0;hashes=set()
    for i in expected:
        l=found.get((i,"LF"));h=found.get((i,"HF"))
        if l and h and l["status"]==h["status"]=="OK":
            require(l["input_sha256"]==h["input_sha256"] and l["normalized_sha256"]==h["normalized_sha256"] and l["input_sha256"] not in hashes,"pair hash");hashes.add(l["input_sha256"]);matched+=1
    ok=not missing and not failed and matched==PAIRS and shards==set(range(-1,SHARDS)) and len(pkgs)==1
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    summary=dict(expected_pairs=PAIRS,matched_pairs=matched,expected_solves=TOTAL,received=len(found),missing=missing,failed=failed,shards=sorted(shards),record_count=len(records),pass_audit=ok,input_sha256=INPUT_SHA,solver_sha256=base.SOLVER_SHA,data_sha256=base.DATA_SHA,hf_model_sha256=hf.MODEL_SHA,lf_model_sha256=LF_SHA,solver_sum_s={arm:sum(r.get("solver_wall_s",0.) for (i,f),r in found.items() if f==arm and r["status"]=="OK") for arm in ("HF","LF")})
    hf.write(out/"summary.json",summary);hf.write(out/"response_rows.json",dict(rows=[found[k] for k in sorted(found)]))
    print(json.dumps(summary),flush=True);return int(not ok)
def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--check-plan",action="store_true");g.add_argument("--shard",type=int,choices=range(-1,SHARDS));g.add_argument("--audit",type=Path)
    p.add_argument("--out",type=Path,default=Path("results"));a=p.parse_args();rows=plan()
    if a.check_plan:
        ids=[r["id"] for j in range(-1,SHARDS) for r in assigned(rows,j)];require(len(ids)==len(set(ids))==N,"partition")
        print(json.dumps(dict(pairs=PAIRS,solves=TOTAL,preflight=1,shards=[len(assigned(rows,j)) for j in range(SHARDS)],input_sha256=INPUT_SHA)));return 0
    return audit(a,rows) if a.audit is not None else worker(a,rows)
if __name__=="__main__":sys.exit(main())
