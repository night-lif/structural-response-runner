"""Evaluate low-intensity responses of a public nine-story reduced-order model."""
import argparse,base64,hashlib,importlib.metadata as md,json,math,os,shutil,subprocess,sys,time,urllib.request
from pathlib import Path
from fractions import Fraction
import numpy as np
from scipy.signal import resample_poly

UPSTREAM="NHERI-SimCenter/EE-UQ"
BLOBS={
 "Alt_ROM_Simulation_BoucWen_Drift.tcl":"6b1d5a98edb123ad49f250ff537b109ab38b86fe",
 "Nodes.tcl":"c0a038558054daea99089daeb1823b0890d17871",
 "Materials.tcl":"de5a9b9c008f9f13ebdd499aa586f16a6b3da878",
 "Elements.tcl":"880c3a12e33d0cf8d6dcca0d3ebd8ef1f70623b1",
 "LICENSE":"6b7f3ce0890307c19d9a1c48dd8343508f8bb8e1"}
DATA_SHA="1ec7cf3e981e45f943402568dfe5ef055624c0ba52d5746e7f5a7a1bdc140c6d"
SOLVER_SHA="511df96dc23ccbb5a91396400a2793055aa92765adb780edeb168257da360c42"
DT=.01;T=25.;ACTIVE=20.;T1=2.2741635093;SHARDS=8
LEVELS=np.geomspace(.01,.08,9)[:-1]
DRIVER=r'''
wipe
source model.tcl
set nodes {10 1 2 3 4 5 6 7 8 9}
set dt 0.01
set nsteps 2500
set wi [lindex $omega 0]
set wj [lindex $omega 2]
if {$wi <= 0 || $wj <= 0} {error "Invalid first/third eigenfrequency"}
set zeta 0.02
set a0 [expr {2.0*$zeta*$wi*$wj/($wi+$wj)}]
set a1 [expr {2.0*$zeta/($wi+$wj)}]
rayleigh $a0 0.0 $a1 0.0
wipeAnalysis
timeSeries Path 9001 -dt 0.01 -filePath accel_mps2.txt -factor 3.280839895013123
pattern UniformExcitation 9001 1 -accel 9001
constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-8 50 0
algorithm NewtonLineSearch
integrator Newmark 0.5 0.25
analysis Transient
set f [open trajectory.csv w]
puts $f "time_s,drift1,drift2,drift3,drift4,drift5,drift6,drift7,drift8,drift9"
proc saveDrift {f nodes} {
    set values [list [getTime]]
    for {set i 1} {$i < [llength $nodes]} {incr i} {
        set a [lindex $nodes [expr {$i-1}]]
        set b [lindex $nodes $i]
        set h [expr {[nodeCoord $b 2]-[nodeCoord $a 2]}]
        if {$h <= 0} {error "Invalid floor height"}
        lappend values [expr {abs([nodeDisp $b 1]-[nodeDisp $a 1])/$h}]
    }
    puts $f [join $values ,]
}
saveDrift $f $nodes
set ok 0
set completed 0
for {set i 0} {$i < $nsteps} {incr i} {
    set ok [analyze 1 $dt]
    if {$ok != 0} {break}
    incr completed
    saveDrift $f $nodes
}
close $f
set meta [open solver_status.txt w]
puts $meta "code=$ok"
puts $meta "steps=$completed"
puts $meta "time=[getTime]"
puts $meta "period1=[expr {2.0*acos(-1.0)/$wi}]"
puts $meta "nodes=[llength [getNodeTags]]"
puts $meta "elements=[llength [getEleTags]]"
close $meta
if {$ok != 0 || $completed != $nsteps} {exit 2}
wipe
exit 0
'''
def sha(data):return hashlib.sha256(data).hexdigest()
def blobsha(data):return hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
def download_models(cache):
    cache.mkdir(parents=True,exist_ok=True)
    commit="97c0507d7d60ae8ac879fc3f8d7c93ae85975556"
    for name,expected in BLOBS.items():
        path=name if name=="LICENSE" else "Examples/eeuq-0011/src/model2/"+name
        url=f"https://raw.githubusercontent.com/{UPSTREAM}/{commit}/{path}"
        req=urllib.request.Request(url,headers={"User-Agent":"public-structural-benchmark"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req,timeout=60) as res:data=res.read()
                break
            except (OSError,TimeoutError):
                if attempt==2:raise
                time.sleep(2**attempt)
        if blobsha(data)!=expected:raise ValueError("public blob hash mismatch: "+name)
        (cache/name).write_bytes(data)
def materialize(cache,folder):
    for name in BLOBS:shutil.copyfile(cache/name,folder/name)
    model=(cache/"Alt_ROM_Simulation_BoucWen_Drift.tcl").read_text()
    old="set numMode 27"
    if model.count(old)!=1:raise ValueError("eigen initialization changed")
    model=model.replace(old,"for {set j 1} {$j <= 9} {incr j} {fix $j 0 1 1}\nset numMode 9")
    (folder/"model.tcl").write_text(model)
    (folder/"run.tcl").write_text(DRIVER)
    return sha(model.encode())
def spectral_accel(a):
    w=2*math.pi/T1;k=w*w;c=.10*w;dt=DT
    u=v=0.;acc=-float(a[0]);peak=0.
    den=1.+.5*dt*c+.25*dt*dt*k
    for val in a[1:]:
        up=u+dt*v+.25*dt*dt*acc;vp=v+.5*dt*acc
        aa=(-float(val)-c*vp-k*up)/den
        u=up+.25*dt*dt*aa;v=vp+.5*dt*aa;acc=aa;peak=max(peak,abs(u))
    return k*peak
def load_records():
    import h5py,hdf5plugin
    dist=md.distribution("fema-p695")
    if dist.version!="0.3.0":raise ValueError("unexpected data version")
    path=Path(dist.locate_file("fema_p695/farfield.hdf5"))
    if sha(path.read_bytes())!=DATA_SHA:raise ValueError("dataset mismatch")
    records=[]
    with h5py.File(path,"r") as h:
        group=h["_timeseries"]
        for rid in sorted(group,key=int):
            for comp in sorted(group[rid]):
                g=group[rid][comp]
                x=np.asarray(g["RecordedAcceleration"][()],dtype=float).reshape(-1)
                t=np.asarray(g["Time"][()],dtype=float).reshape(-1)
                if len(x)!=len(t) or len(t)<2 or not np.isfinite(x).all() or not np.isfinite(t).all():raise ValueError("invalid record")
                dt=float(np.median(np.diff(t)))
                if dt<=0 or np.max(abs(np.diff(t)-dt))>1e-6:raise ValueError("nonuniform time")
                ratio=Fraction(dt/DT).limit_denominator(10000)
                if abs(float(ratio)-dt/DT)>1e-8:raise ValueError("unsupported resampling ratio")
                y=resample_poly(x,ratio.numerator,ratio.denominator)
                n=round(ACTIVE/DT)+1
                energy=np.r_[0.,np.cumsum(y*y)]
                start=int(np.argmax(energy[n:]-energy[:-n])) if len(y)>n else 0
                z=np.zeros(n);seg=y[start:start+n];z[:len(seg)]=seg
                taper=min(round(.5/DT),len(seg)//2)
                if taper>0:
                    w=.5*(1-np.cos(np.pi*np.arange(taper+1)/taper))
                    z[:taper+1]*=w;z[len(seg)-taper-1:len(seg)]*=w[::-1]
                z=np.r_[z,np.zeros(round((T-ACTIVE)/DT))]
                sa=spectral_accel(z)
                if len(z)!=2501 or not math.isfinite(sa) or sa<=1e-12:raise ValueError("invalid spectrum")
                normalized=z/sa
                records.append((normalized,int(rid),str(comp),sha(normalized.astype("<f8").tobytes())))
    if len(records)!=44 or len({(r[1],r[2]) for r in records})!=44:raise ValueError("record count")
    return records
def plan():
    return [dict(id=8*j+k,record_index=j,Sa_g=float(x),fidelity="LF") for j in range(44) for k,x in enumerate(LEVELS)]
def solve_one(spec,records,cache,work,solver):
    folder=work/f"case-{spec['id']}";folder.mkdir()
    z,rid,comp,zhash=records[spec["record_index"]]
    a=z*(spec["Sa_g"]*9.80665);data="".join(f"{v:.17g}\n" for v in a).encode()
    actual=spectral_accel(a)/9.80665
    if abs(actual-spec["Sa_g"])>1e-10:raise ValueError("Sa normalization")
    row=dict(**spec,record_id=rid,component=comp,normalized_sha256=zhash,input_sha256=sha(data),check_sa_g=actual,status="FAILED")
    try:
        row["adapted_model_sha256"]=materialize(cache,folder)
        (folder/"accel_mps2.txt").write_bytes(data)
        start=time.perf_counter()
        with (folder/"solver.log").open("wb") as log:
            proc=subprocess.run([solver,"run.tcl"],cwd=folder,stdout=log,stderr=subprocess.STDOUT,timeout=1800,env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1"))
        row["solver_wall_s"]=time.perf_counter()-start
        st=dict(line.split("=",1) for line in (folder/"solver_status.txt").read_text().splitlines())
        row["solver_status"]=st;row["returncode"]=proc.returncode
        if proc.returncode or int(st["code"]) or int(st["steps"])!=2500 or abs(float(st["time"])-25)>1e-6 or tuple(int(st[k]) for k in ("nodes","elements"))!=(10,45):raise ValueError("incomplete or wrong topology")
        a=np.loadtxt(folder/"trajectory.csv",delimiter=",",skiprows=1)
        if a.shape!=(2501,10) or not np.isfinite(a).all() or not np.allclose(a[:,0],np.arange(2501)*.01,rtol=0,atol=1e-7) or np.any(a[:,1:]<0):raise ValueError("bad trajectory")
        Q=np.maximum.accumulate(a[:,1:],axis=0)[100::100]
        if not 2.27<float(st["period1"])<2.28:raise ValueError("fundamental period outside benchmark range")
        if Q.shape!=(25,9) or not np.isfinite(Q).all() or np.any(np.diff(Q,axis=0)<0) or Q[-1].max()<=0:raise ValueError("invalid cumulative response")
        row.update(status="OK",prefix_floor_maxima=Q.tolist())
    except Exception as exc:row["error"]=type(exc).__name__+": "+str(exc)
    finally:shutil.rmtree(folder,ignore_errors=True)
    return row
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--shard",type=int,choices=range(SHARDS))
    ap.add_argument("--out",type=Path,default=Path("results"))
    ap.add_argument("--check-plan",action="store_true")
    ap.add_argument("--preflight",action="store_true")
    a=ap.parse_args()
    specs=plan()
    assert len(specs)==352 and len({s["id"] for s in specs})==352
    if a.check_plan:
        print(json.dumps({"count":len(specs),"levels_g":LEVELS.tolist(),"per_shard":[sum(s["id"]%SHARDS==j for s in specs) for j in range(SHARDS)]}))
        return 0
    if a.shard is None and not a.preflight:ap.error("--shard or --preflight required")
    if a.shard is not None and a.preflight:ap.error("choose one operation")
    solver=shutil.which("OpenSees")
    actual_sha=sha(Path(solver).read_bytes()) if solver else None
    prefix=os.environ.get("CONDA_PREFIX")
    diagnostic=dict(executable=solver,realpath=str(Path(solver).resolve()) if solver else None,conda_prefix=prefix,actual_sha256=actual_sha,expected_sha256=SOLVER_SHA,python=sys.version)
    print(json.dumps(diagnostic),flush=True)
    if prefix!="/home/runner/miniconda3/envs/e99":raise ValueError("unexpected installation prefix")
    if not solver or actual_sha!=SOLVER_SHA:raise ValueError("solver missing or binary hash mismatch")
    pkg=Path(prefix)/"conda-meta"/"opensees-3.8.0-py311h7bdf838_6.json"
    if not pkg.is_file():raise ValueError("unexpected solver package")
    package=json.loads(pkg.read_text())
    if package.get("version")!="3.8.0" or package.get("build")!="py311h7bdf838_6":raise ValueError("unexpected solver build")
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    work=out.parent/"scratch";work.mkdir(exist_ok=False)
    cache=work/"models";download_models(cache);records=load_records()
    result=dict(shard=a.shard,data_sha256=DATA_SHA,solver_sha256=actual_sha,package_versions={k:md.version(k) for k in ("numpy","scipy","h5py","hdf5plugin","fema-p695")},rows=[])
    if a.preflight:
        result["solver_diagnostic"]=diagnostic
        for i,j in enumerate((0,11,22,33,0)):
            spec=dict(id=10000+i,record_index=j,Sa_g=.08,fidelity="LF")
            result["rows"].append(solve_one(spec,records,cache,work,solver))
            (out/"preflight.json").write_text(json.dumps(result,allow_nan=False))
        ok=all(z["status"]=="OK" for z in result["rows"])
        diff=None
        if ok:
            x,y=result["rows"][0],result["rows"][-1]
            diff=float(np.max(abs(np.array(x["prefix_floor_maxima"])-np.array(y["prefix_floor_maxima"]))))
            ok=x["input_sha256"]==y["input_sha256"] and diff<=1e-10
        result.update(pass_preflight=bool(ok),repeat_max_abs_difference=diff)
        (out/"preflight.json").write_text(json.dumps(result,allow_nan=False))
        print(json.dumps(dict(pass_preflight=bool(ok),checks=len(result["rows"]),repeat_max_abs_difference=diff,solver_sha256=actual_sha)),flush=True)
        return int(not ok)
    for spec in specs:
        if spec["id"]%SHARDS!=a.shard:continue
        row=solve_one(spec,records,cache,work,solver)
        result["rows"].append(row)
        (out/"responses.json").write_text(json.dumps(result,allow_nan=False))
        print("case",row["id"],row["status"],flush=True)
    return int(any(row["status"]!="OK" for row in result["rows"]))
if __name__=="__main__":sys.exit(main())
