"""Resume only the listed structural response evaluations."""
import argparse
import csv
import hashlib
import importlib.metadata as md
import io
import json
import platform
from pathlib import Path
import structural_bulk as m

def plan():
    raw=Path(__file__).with_name("structural_continuation_inputs.csv").read_bytes()
    sha=hashlib.sha256(raw).hexdigest()
    m.require(sha=="89d992ce7071676b55678ecf4822dd5810a221c42213dd4772c7981bf274e5b5","input digest")
    rd=csv.DictReader(io.StringIO(raw.decode("ascii")))
    m.require(rd.fieldnames==["id","record_index","Sa_g","fidelity"],"input schema")
    rows=[(int(x["id"]),int(x["record_index"]),float(x["Sa_g"]),x["fidelity"]) for x in rd]
    m.require(len(rows)==393 and len({(i,f) for i,_,_,f in rows})==393,"input count")
    m.require(all(0<=r<44 and .01<s<.45 and f in ("HF","LF") for i,r,s,f in rows),"input domain")
    m.require(sum(f=="HF" for i,r,s,f in rows)==40,"fidelity coverage")
    return sha,rows

def split(rows):
    pilot=next(r for r in rows if r[-1]=="HF")
    work=[r for r in rows if r!=pilot and r[-1]=="HF"]+[r for r in rows if r[-1]=="LF"]
    return {-1:[pilot],**{k:work[k::16] for k in range(16)}}

def main():
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--check-plan",action="store_true")
    g.add_argument("--shard",type=int,choices=range(-1,16))
    p.add_argument("--out",type=Path,default=Path("results"))
    a=p.parse_args()
    sha,rows=plan()
    shards=split(rows)
    m.require(sorted(r for rs in shards.values() for r in rs)==sorted(rows),"shard partition")
    if a.check_plan:
        print(json.dumps({"requests":len(rows),"shards":{k:len(rs) for k,rs in shards.items()},"plan_sha256":sha}))
        return 0
    sol,pin=m.hf.solver_info()
    m.require(pin=="511df96dc23ccbb5a91396400a2793055aa92765adb780edeb168257da360c42","frozen OpenSees digest")
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    work=out.parent/"scratch";work.mkdir()
    hc=work/"hf_models";lc=work/"lf_models"
    m.hf.public_model(hc);m.lf_source(lc,work)
    records=m.base.load_records()
    q={"shard":a.shard,"plan_sha256":sha,"solver_sha256":pin,"data_sha256":m.base.DATA_SHA,"hf_model_sha256":m.hf.MODEL_SHA,"lf_model_sha256":m.LF_SHA,"package_versions":{k:md.version(k) for k in ("numpy","scipy","h5py","hdf5plugin","fema-p695")},"runner_platform":platform.platform(),"rows":[]}
    for i,idx,sa,f in shards[a.shard]:
        spec={"id":i,"record_index":idx,"Sa_g":sa}
        r=m.hf.solve(spec,records,hc,work,sol) if f=="HF" else m.base.solve_one(dict(spec,fidelity="LF"),records,lc,work,sol)
        m.require((r["id"],r["record_index"],r["Sa_g"],r["fidelity"])==(i,idx,sa,f),"unexpected result identity")
        q["rows"].append(r);m.hf.write(out/"responses.json",q)
        if r["status"]=="OK":m.valid(r,f)
        print(i,f,r["status"],flush=True)
    return int(any(r["status"]!="OK" for r in q["rows"]))

if __name__=="__main__":
    raise SystemExit(main())
