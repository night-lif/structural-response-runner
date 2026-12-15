"""Public HF/LF response sweep retaining actual instantaneous absolute drift histories."""
import argparse,csv,json,sys,shutil,importlib.metadata as md,re
from pathlib import Path
from unittest.mock import patch
import numpy as np
import run as base
import hf_response as hf
import paired_response as paired
ROOT=Path(__file__).resolve().parent
INPUT=ROOT/"response_batch11_inputs.csv"
INPUT_SHA="45a9613350b6e907f04975166ab87469697041575e6f0c6f0e64b34912a4bb6e"
N=35;SHARDS=8
require=hf.require
def plan():
    require(hf.sha(INPUT)==INPUT_SHA,"input hash")
    with INPUT.open(newline="") as f:
        rd=csv.DictReader(f);require(rd.fieldnames==["id","record_index","Sa_g","fidelity"],"schema")
        rows=[dict(id=int(r["id"]),record_index=int(r["record_index"]),Sa_g=float(r["Sa_g"]),fidelity=r["fidelity"]) for r in rd]
    require(len(rows)==N and len({r["id"] for r in rows})==N,"count")
    require(all(0<=r["record_index"]<44 and .01<=r["Sa_g"]<=.45 and r["fidelity"] in ("HF","LF") for r in rows),"domain")
    require(len({(r["record_index"],r["Sa_g"],r["fidelity"]) for r in rows})==N,"duplicate coordinates")
    h={(r["record_index"],r["Sa_g"]) for r in rows if r["fidelity"]=="HF"}
    l={(r["record_index"],r["Sa_g"]) for r in rows if r["fidelity"]=="LF"}
    require(len(h)==21 and len(l)==14 and len(h&l)==0,"fidelity counts")
    rows=sorted(rows,key=lambda r: (0 if r["id"]==960000 else 1 if r["id"]==960001 else 2,r["id"]))
    require(rows[0]["fidelity"]=="HF" and rows[1]["fidelity"]=="LF" and (rows[0]["record_index"],rows[0]["Sa_g"])!=(rows[1]["record_index"],rows[1]["Sa_g"]),"first distinct HF/LF inputs")
    return rows
def assigned(rows,shard):
    if shard==-1:return rows[:2]
    out=[]
    for arm in ("LF","HF"):
        group=[r for r in rows[2:] if r["fidelity"]==arm]
        out.extend(r for i,r in enumerate(group) if i%SHARDS==shard)
    return out
def check_history(r,a):
    paired.valid(r,r["fidelity"])
    require(a.shape==(2501,10) and a.dtype==np.dtype("float64") and np.isfinite(a).all(),"trajectory shape or dtype")
    require(np.allclose(a[:,0],np.arange(2501)*.01,atol=1e-7,rtol=0) and np.all(a[:,1:]>=0),"time grid or response")
    require(np.array_equal(np.maximum.accumulate(a[:,1:],axis=0)[100::100],np.asarray(r["prefix_floor_maxima"])),"prefix mismatch")
    require(base.sha(np.asarray(a,dtype="<f8").tobytes())==r["trajectory_sha256"],"trajectory hash")
def solve(spec,records,hc,lc,work,solver,out):
    # Capture the actual validated solver trajectory before the unchanged
    # worker cleans its scratch directory. No changes to OpenSees or model.
    a=[]
    original=np.loadtxt
    def capture(*args,**kwargs):
        v=original(*args,**kwargs)
        if args and Path(args[0]).name=="trajectory.csv":a.append(v.copy())
        return v
    arm=spec["fidelity"]
    with patch.object(np,"loadtxt",side_effect=capture):
        if arm=="HF":
            r=hf.solve({k:v for k,v in spec.items() if k!="fidelity"},records,hc,work,solver)
        else:r=base.solve_one(spec,records,lc,work,solver)
    if r["status"]=="OK":
        require(len(a)==1,"capture count")
        r["trajectory_sha256"]=base.sha(np.asarray(a[0],dtype="<f8").tobytes())
        check_history(r,a[0])
        np.savez_compressed(out/"trajectories"/(str(r["id"])+".npz"),trajectory=a[0])
    return r
def worker(a,rows):
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False);(out/"trajectories").mkdir()
    work=out.parent/"scratch";work.mkdir()
    hc=work/"hf_models";lc=work/"lf_models"
    hf.public_model(hc);paired.lf_source(lc,work);solver,actual=hf.solver_info();records=base.load_records()
    result=dict(shard=a.shard,input_sha256=INPUT_SHA,solver_sha256=actual,data_sha256=base.DATA_SHA,hf_model_sha256=hf.MODEL_SHA,lf_model_sha256=paired.LF_SHA,package_versions={k:md.version(k) for k in ("numpy","scipy","h5py","hdf5plugin","fema-p695")},rows=[])
    for spec in assigned(rows,a.shard):
        r=solve(spec,records,hc,lc,work,solver,out)
        result["rows"].append(r);hf.write(out/"responses.json",result)
        print("case",r["id"],r["fidelity"],r["status"],flush=True)
    if a.shard==-1 and all(r["status"]=="OK" for r in result["rows"]):
        require(len(result["rows"])==2 and result["rows"][0]["input_sha256"]!=result["rows"][1]["input_sha256"],"distinct preflight input hashes")
    return int(any(r["status"]!="OK" for r in result["rows"]))
def audit(a,rows):
    expected={r["id"]:r for r in rows};found={};shards=set();pkgs=set();records={};pairhash={}
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False);(out/"trajectories").mkdir()
    for p in sorted(a.audit.rglob("responses.json")):
        s=json.loads(p.read_text());j=s["shard"];require(j in range(-1,SHARDS) and j not in shards,"shard")
        shards.add(j);pkgs.add(json.dumps(s["package_versions"],sort_keys=True))
        require((s["input_sha256"],s["solver_sha256"],s["data_sha256"],s["hf_model_sha256"],s["lf_model_sha256"])==(INPUT_SHA,base.SOLVER_SHA,base.DATA_SHA,hf.MODEL_SHA,paired.LF_SHA),"provenance")
        allowed={r["id"] for r in assigned(rows,j)}
        for r in s["rows"]:
            i=r["id"];require(i in allowed and i not in found,"unexpected or duplicate response")
            require(all(r[k]==expected[i][k] for k in ("record_index","Sa_g","fidelity")),"input mismatch")
            found[i]=r
            if r["status"]!="OK":continue
            path=p.parent/"trajectories"/(str(i)+".npz")
            with np.load(path,allow_pickle=False) as z:
                require(z.files==["trajectory"],"trajectory keys");check_history(r,z["trajectory"])
            shutil.copyfile(path,out/"trajectories"/path.name)
            idx=r["record_index"];meta=(r["record_id"],r["component"],r["normalized_sha256"])
            require(records.setdefault(idx,meta)==meta,"record metadata")
            h=r["input_sha256"];require(re.fullmatch("[0-9a-f]{64}",h) and re.fullmatch("[0-9a-f]{64}",meta[2]),"record hash")
            require(pairhash.setdefault((idx,r["Sa_g"]),h)==h,"paired motion mismatch")
    missing=sorted(set(expected)-set(found));failed=sorted(i for i,r in found.items() if r["status"]!="OK")
    ok=not missing and not failed and len(records)==len({r['record_index'] for r in rows}) and len(pairhash)==35 and len(set(pairhash.values()))==35 and shards==set(range(-1,SHARDS)) and len(pkgs)==1
    summary=dict(expected=N,received=len(found),missing=missing,failed=failed,pass_audit=ok,record_count=len(records),shards=sorted(shards),input_sha256=INPUT_SHA,solver_sha256=base.SOLVER_SHA,data_sha256=base.DATA_SHA,hf_model_sha256=hf.MODEL_SHA,lf_model_sha256=paired.LF_SHA,valid_by_fidelity={arm:sum(r["fidelity"]==arm and r["status"]=="OK" for r in found.values()) for arm in ("HF","LF")},solver_sum_s={arm:sum(r.get("solver_wall_s",0) for r in found.values() if r["fidelity"]==arm and r["status"]=="OK") for arm in ("HF","LF")})
    hf.write(out/"summary.json",summary);hf.write(out/"response_rows.json",dict(rows=[found[i] for i in sorted(found)]))
    print(json.dumps(summary),flush=True);return int(not ok)
def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--check-plan",action="store_true");g.add_argument("--shard",type=int,choices=range(-1,SHARDS));g.add_argument("--audit",type=Path)
    p.add_argument("--out",type=Path,default=Path("results"));a=p.parse_args();rows=plan()
    if a.check_plan:
        ids=[r["id"] for j in range(-1,SHARDS) for r in assigned(rows,j)];require(len(ids)==len(set(ids))==N,"partition")
        print(json.dumps(dict(count=N,preflight=2,shards=[{arm:sum(r["fidelity"]==arm for r in assigned(rows,j)) for arm in ("HF","LF")} for j in range(SHARDS)],input_sha256=INPUT_SHA)));return 0
    return audit(a,rows) if a.audit is not None else worker(a,rows)
if __name__=="__main__":sys.exit(main())
