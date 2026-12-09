"""Public nine-story nonlinear finite-element response worker.
The input table contains only anonymous case IDs, public record indices and spectral acceleration.
"""
import argparse,csv,hashlib,importlib.metadata as md,json,math,os,platform,re,shutil,subprocess,sys,time,urllib.request
from pathlib import Path
import numpy as np
import run as base

ROOT=Path(__file__).resolve().parent
INPUT=ROOT/"response_inputs.csv"
INPUT_SHA="1c055cdff44b21cdb3d20ae74460f67ec3a089b397d89831a270db3e55e6d7c4"
MODEL_SHA="f2183357a0bae0ec9e1bf1633eacb66bacd4bddce417a8ee70248140ecd16381"
UPSTREAM="NHERI-SimCenter/EE-UQ"
COMMIT="97c0507d7d60ae8ac879fc3f8d7c93ae85975556"
BLOBS={"benchmark_9st_model.tcl":"8bc76236cb2738bc2994505bc7012fdd4ffd78f",
       "Wsection.tcl":"e437fdab557f599f466581815bfd34a942cc1285",
       "LICENSE":"6b7f3ce0890307c19d9a1c48dd8343508f8bb8e1"}
PAT=re.compile(r"(?m)^[ \t]*element[ \t]+nonlinearBeamColumn[ \t]+(\d+)[ \t]+(\d+)[ \t]+(\d+)[ \t]+\$np[ \t]+(\d+)[ \t]+\$(IDColTransf|IDBeamTransf)[ \t]*;[^\n]*")
DRIVER=base.DRIVER.replace("set nodes {10 1 2 3 4 5 6 7 8 9}","set nodes {7 13 19 25 31 37 43 49 55 61}")
N=1056;SHARDS=32
def require(x,msg):
    if not x:raise ValueError(msg)
def sha(p):return base.sha(Path(p).read_bytes())
def write(p,obj):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,allow_nan=False))
    tmp.replace(p)
def plan():
    require(sha(INPUT)==INPUT_SHA,"input hash mismatch")
    with INPUT.open(newline="") as f:
        rd=csv.DictReader(f);require(rd.fieldnames==["id","record_index","Sa_g"],"input schema")
        rows=[dict(id=int(x["id"]),record_index=int(x["record_index"]),Sa_g=float(x["Sa_g"])) for x in rd]
    require(len(rows)==N and len({r["id"] for r in rows})==N,"input count")
    require({r["record_index"] for r in rows}==set(range(44)),"record coverage")
    require(all(.01<=r["Sa_g"]<=.45 for r in rows),"intensity")
    require(len({(r["record_index"],r["Sa_g"]) for r in rows})==N,"duplicate input")
    return rows
def assigned(rows,shard):
    # The gate consumes the first scheduled input. It is not solved twice.
    return rows[:1] if shard==-1 else [r for i,r in enumerate(rows[1:]) if i%SHARDS==shard]
def public_model(cache):
    cache.mkdir(parents=True,exist_ok=True)
    for name,expected in BLOBS.items():
        path=name if name=="LICENSE" else "Examples/eeuq-0011/src/model1/"+name
        url=f"https://raw.githubusercontent.com/{UPSTREAM}/{COMMIT}/{path}"
        req=urllib.request.Request(url,headers={"User-Agent":"public-structural-benchmark"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req,timeout=90) as res:data=res.read()
                break
            except (OSError,TimeoutError):
                if attempt==2:raise
                time.sleep(2**attempt)
        require(base.blobsha(data)==expected,"public model blob hash: "+name)
        (cache/name).write_bytes(data)
    s=(cache/"benchmark_9st_model.tcl").read_text()
    old="analyze 1 \n"
    require(s.count(old)==1,"static initialization changed")
    s=s.replace(old,'if {[analyze 1] != 0} {error "HF initialization failed"}\n')
    s,n=re.subn(r"(?m)^([ \t]*set[ \t]+np[ \t]+)5(?=[ \t]*;)",lambda m:m.group(1)+"10",s)
    require(n==1,"integration point definition")
    s,n=re.subn(r"(?m)^([ \t]*set ColTransfType[ \t]+)Linear(?=[ \t]*;)",lambda m:m.group(1)+"Corotational",s)
    require(n==1,"column transformation")
    s,n=re.subn(r"(?m)^([ \t]*geomTransf[ \t]+)Linear([ \t]+\$IDBeamTransf[ \t]*;?[ \t]*)$",lambda m:m.group(1)+"Corotational"+m.group(2),s)
    require(n==1,"beam transformation")
    def split(m):
        tag,ni,nj,sec,trans=m.groups();tag=int(tag);ni=int(ni);nj=int(nj)
        mid=1000+10*tag+1
        return "\n".join([
            f'node {mid} [expr {{[nodeCoord {ni} 1]+0.5*([nodeCoord {nj} 1]-[nodeCoord {ni} 1])}}] [expr {{[nodeCoord {ni} 2]+0.5*([nodeCoord {nj} 2]-[nodeCoord {ni} 2])}}];',
            f'element nonlinearBeamColumn {tag} {ni} {mid} $np {sec} {chr(36)}{trans};',
            f'element nonlinearBeamColumn {mid} {mid} {nj} $np {sec} {chr(36)}{trans};'])
    s,n=PAT.subn(split,s)
    require(n==134,"member count")
    require(base.sha(s.encode())==MODEL_SHA,"adapted model hash mismatch")
    (cache/"model.tcl").write_text(s)
    require(DRIVER!=base.DRIVER,"driver node substitution")
    (cache/"run.tcl").write_text(DRIVER)
def solver_info():
    executable=shutil.which("OpenSees")
    prefix=os.environ.get("CONDA_PREFIX")
    actual=sha(executable) if executable else None
    print(json.dumps(dict(executable=executable,prefix=prefix,solver_sha256=actual,python=sys.version)),flush=True)
    require(prefix=="/home/runner/miniconda3/envs/e99","unexpected conda prefix")
    require(executable and actual==base.SOLVER_SHA,"solver hash mismatch")
    pkg=Path(prefix)/"conda-meta"/"opensees-3.8.0-py311h7bdf838_6.json"
    require(pkg.is_file(),"missing package record")
    p=json.loads(pkg.read_text())
    require(p["version"]=="3.8.0" and p["build"]=="py311h7bdf838_6","solver package build")
    return executable,actual
def solve(spec,records,cache,work,solver):
    folder=work/f"case-{spec['id']}";folder.mkdir()
    z,rid,comp,zhash=records[spec["record_index"]]
    a=z*(spec["Sa_g"]*9.80665)
    data="".join(f"{v:.17g}\n" for v in a).encode()
    actual=base.spectral_accel(a)/9.80665
    require(abs(actual-spec["Sa_g"])<=1e-10,"spectral acceleration mismatch")
    row=dict(**spec,fidelity="HF",record_id=rid,component=comp,normalized_sha256=zhash,input_sha256=base.sha(data),check_sa_g=actual,adapted_model_sha256=MODEL_SHA,status="FAILED")
    start=None
    try:
        for name in ("model.tcl","run.tcl","Wsection.tcl"):
            shutil.copyfile(cache/name,folder/name)
        (folder/"accel_mps2.txt").write_bytes(data)
        start=time.perf_counter()
        with (folder/"solver.log").open("wb") as log:
            proc=subprocess.run([solver,"run.tcl"],cwd=folder,stdout=log,stderr=subprocess.STDOUT,timeout=1800,
              env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1"))
        row["solver_wall_s"]=time.perf_counter()-start
        row["returncode"]=proc.returncode
        st=dict(line.split("=",1) for line in (folder/"solver_status.txt").read_text().splitlines())
        row["solver_status"]=st
        require(proc.returncode==0 and int(st["code"])==0 and int(st["steps"])==2500 and abs(float(st["time"])-25)<=1e-6,"incomplete solve")
        require(tuple(int(st[k]) for k in ("nodes","elements"))==(234,268),"topology")
        require(abs(float(st["period1"])-2.2741635093053527)<=1e-8,"fundamental period")
        a=np.loadtxt(folder/"trajectory.csv",delimiter=",",skiprows=1)
        require(a.shape==(2501,10) and np.isfinite(a).all(),"trajectory shape or nonfinite response")
        require(np.allclose(a[:,0],np.arange(2501)*.01,rtol=0,atol=1e-7) and not np.any(a[:,1:]<0),"time or drift")
        Q=np.maximum.accumulate(a[:,1:],axis=0)[100::100]
        require(Q.shape==(25,9) and np.isfinite(Q).all() and np.all(np.diff(Q,axis=0)>=0) and Q[-1].max()>0,"invalid cumulative extrema")
        row.update(status="OK",prefix_floor_maxima=Q.tolist())
    except Exception as exc:
        row["error"]=type(exc).__name__+": "+str(exc)
        if start is not None and "solver_wall_s" not in row:row["solver_wall_s"]=time.perf_counter()-start
        log=folder/"solver.log"
        if log.is_file():row["solver_log_tail"]=log.read_text(errors="replace")[-2000:]
    finally:
        shutil.rmtree(folder,ignore_errors=True)
    return row
def worker(args,rows):
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    work=out.parent/"scratch";work.mkdir(exist_ok=False)
    cache=work/"models";public_model(cache)
    solver,actual=solver_info();records=base.load_records()
    cpu=next((l.split(":",1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines() if l.startswith("model name")),"unknown")
    result=dict(shard=args.shard,input_sha256=INPUT_SHA,data_sha256=base.DATA_SHA,solver_sha256=actual,adapted_model_sha256=MODEL_SHA,
                cpu=cpu,python=sys.version,platform=platform.platform(),package_versions={k:md.version(k) for k in ("numpy","scipy","h5py","hdf5plugin","fema-p695")},rows=[])
    for spec in assigned(rows,args.shard):
        row=solve(spec,records,cache,work,solver);result["rows"].append(row)
        write(out/"responses.json",result)
        print("case",row["id"],row["status"],row.get("solver_wall_s"),flush=True)
    return int(any(row["status"]!="OK" for row in result["rows"]))
def audit(args,rows):
    expected={r["id"]:r for r in rows}
    by_id={};shards=set();records={};hashes=set();pkgs=set();errors=[]
    for path in sorted(args.audit.rglob("responses.json")):
        s=json.loads(path.read_text());shard=s["shard"]
        require(shard in range(-1,SHARDS) and shard not in shards,"duplicate or invalid shard")
        shards.add(shard)
        require(s["input_sha256"]==INPUT_SHA and s["solver_sha256"]==base.SOLVER_SHA and s["data_sha256"]==base.DATA_SHA and s["adapted_model_sha256"]==MODEL_SHA,"provenance mismatch")
        pkgs.add(json.dumps(s["package_versions"],sort_keys=True))
        allowed={r["id"] for r in assigned(rows,shard)}
        for r in s["rows"]:
            i=r["id"]
            require(i in allowed and i not in by_id,"unexpected or duplicate input")
            require(r["record_index"]==expected[i]["record_index"] and r["Sa_g"]==expected[i]["Sa_g"] and r["fidelity"]=="HF","input mismatch")
            by_id[i]=r
            if r["status"]!="OK":continue
            require(r["adapted_model_sha256"]==MODEL_SHA and r["returncode"]==0,"model mismatch or failed solve")
            st=r["solver_status"]
            require(int(st["code"])==0 and int(st["steps"])==2500 and abs(float(st["time"])-25)<=1e-6 and (int(st["nodes"]),int(st["elements"]))==(234,268) and abs(float(st["period1"])-2.2741635093053527)<=1e-8,"solver status")
            Q=np.asarray(r["prefix_floor_maxima"],dtype=float)
            require(Q.shape==(25,9) and np.isfinite(Q).all() and np.all(Q>=0) and np.all(np.diff(Q,axis=0)>=0),"response audit")
            require(math.isfinite(r["solver_wall_s"]) and r["solver_wall_s"]>=0 and abs(r["check_sa_g"]-r["Sa_g"])<=1e-10,"timing or scaling")
            j=r["record_index"];m=(r["record_id"],r["component"],r["normalized_sha256"])
            require(re.fullmatch("[0-9a-f]{64}",r["normalized_sha256"]) and records.setdefault(j,m)==m,"record hash")
            h=r["input_sha256"];require(re.fullmatch("[0-9a-f]{64}",h) and h not in hashes,"duplicate or invalid input hash");hashes.add(h)
    missing=sorted(set(expected)-set(by_id));failed=sorted(i for i,r in by_id.items() if r["status"]!="OK")
    ok=not missing and not failed and shards==set(range(-1,SHARDS)) and len(records)==44 and len(hashes)==N and len(pkgs)==1
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    summary=dict(expected=N,received=len(by_id),valid=len(by_id)-len(failed),missing=missing,failed=failed,shards=sorted(shards),record_count=len(records),
                 pass_audit=ok,input_sha256=INPUT_SHA,solver_sha256=base.SOLVER_SHA,adapted_model_sha256=MODEL_SHA,data_sha256=base.DATA_SHA,
                 solver_sum_s=sum(r.get("solver_wall_s",0.) for r in by_id.values() if r["status"]=="OK"))
    write(out/"summary.json",summary)
    with (out/"response_prefixes.csv").open("w",newline="") as f:
        fields=["id","record_index","Sa_g","T_s","HF_system","status","solver_wall_s"]+[f"floor{k}" for k in range(1,10)]
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for spec in rows:
            r=by_id.get(spec["id"],{})
            if r.get("status")!="OK":continue
            for t,Q in enumerate(r["prefix_floor_maxima"],1):
                w.writerow(dict(**spec,T_s=t,HF_system=max(Q),status="OK",solver_wall_s=r["solver_wall_s"],**{f"floor{k+1}":v for k,v in enumerate(Q)}))
    write(out/"response_rows.json",dict(rows=[by_id[i] for i in sorted(by_id)]))
    print(json.dumps(summary),flush=True)
    return int(not ok)
def main():
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--check-plan",action="store_true");g.add_argument("--shard",type=int,choices=range(-1,SHARDS));g.add_argument("--audit",type=Path)
    p.add_argument("--out",type=Path,default=Path("results"))
    a=p.parse_args();rows=plan()
    if a.check_plan:
        ids=[r["id"] for j in range(-1,SHARDS) for r in assigned(rows,j)]
        require(len(ids)==N and len(set(ids))==N,"partition")
        print(json.dumps(dict(count=N,preflight=1,shards=[len(assigned(rows,j)) for j in range(SHARDS)],input_sha256=INPUT_SHA)));return 0
    return audit(a,rows) if a.audit is not None else worker(a,rows)
if __name__=="__main__":sys.exit(main())
