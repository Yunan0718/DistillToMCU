"""Build per-dataset four-seed growth data for prospective run5 figures."""
import json, math, os, statistics
FIG=os.path.dirname(os.path.abspath(__file__)); OUT=os.path.join(os.path.dirname(FIG),"poc","output")
T95_N4=3.182; SEEDS=[42,123,999,777]
DATASETS={"seed42":"Synthetic 42","seed123":"Synthetic 123","seed999":"Synthetic 999","seed777":"Synthetic 777","strands":"STRANDS Aruba-1","uci_v3":"UCI (Real)","sml2010":"SML2010 (Real)","steel":"Steel Ind. (Real)","airquality":"Air Quality (Real)"}
DIR_MAP={"uci_v3":"uci"}
def load_days(dataset):
 result=[]
 for s in SEEDS:
  dname=DIR_MAP.get(dataset,dataset); p=os.path.join(OUT,f"run5_{dname}_seed{s}","metrics.jsonl"); rows=[]
  if os.path.exists(p):
   with open(p,encoding="utf-8") as f:
    for line in f:
     if line.strip(): rows.append(json.loads(line))
  result.append(rows)
 return result
def build(dataset):
 per=load_days(dataset); nd=max((len(x) for x in per),default=0)
 if not nd: return None
 mean=[];lo=[];hi=[]
 for d in range(1,nd+1):
  vals=[]
  for days in per:
   m=next((x for x in days if x["day"]==d),None)
   if m is not None: vals.append(m["autonomy_rate"])
  if vals:
   m=statistics.mean(vals); sd=statistics.stdev(vals) if len(vals)>1 else 0; half=T95_N4*sd/math.sqrt(len(vals)); mean.append(round(m,2)); lo.append(round(m-half,2)); hi.append(round(m+half,2))
  else: mean.append(None);lo.append(None);hi.append(None)
 ar=[];rules=[];active=[]
 for days in per:
  if days:
   ar.append(days[-1]["autonomy_rate"]); rules.append(days[-1].get("total_rules",0)); active.append(days[-1].get("active_rules",0))
 return {"label":DATASETS[dataset],"n_runs":len(ar),"ar_runs":ar,"ar_mean":round(statistics.mean(ar),2),"ar_std":round(statistics.stdev(ar),2) if len(ar)>1 else 0.0,"rules_mean":round(statistics.mean(rules),1) if rules else 0,"active_mean":round(statistics.mean(active),1) if active else 0,"growth":{"mean":mean,"ci_lo":lo,"ci_hi":hi}}
out={}
for k in DATASETS:
 d=build(k)
 if d: out[k]=d; print(f"[{k}] ar_runs={d['ar_runs']} mean={d['ar_mean']}")
p=os.path.join(FIG,"data_5x.json"); open(p,"w",encoding="utf-8").write(json.dumps(out,indent=1,ensure_ascii=False)); print("saved",p)
