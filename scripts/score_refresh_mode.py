"""Cost of classifying each track only every N processed frames, scored from stored runs (no GPU)."""
import json,time
from pathlib import Path
from pure_eye.metrics.video import evaluate_run, load_labels
L=load_labels()
out={}
for m in ("dfine-s@800+pe-tinyclip39m_ft4","dfine-s+pe-tinyclip39m_ft4","dfine-n+pe-tinyclip8m_ft6"):
    for rf in (0,3,5):
        t0=time.time(); d=Path("runs/tier2_people_5fps")/m; tr={"refresh":rf,"min_score":0.3}
        dev=evaluate_run(d,L,"dev",tracker=tr); thr={v:dev["frame"][v]["thr"] for v in ("raw","online","offline")}
        t=evaluate_run(d,L,"test",thr=thr,tracker=tr)
        c=t["frame"]["online"]["classes"]; k=t["track_online"]
        row={"online_P_R":{g:[round(100*c[g]["P"],1),round(100*c[g]["R"],1),round(100*c[g]["AP50"],1)] for g in ("man","woman")},
             "track_online_P_R":{g:[round(100*k[g]["track_precision"],1),round(100*k[g]["track_recall"],1)] for g in ("man","woman")},
             "flips":round(k["flips_per_track_minute"],2),"clf_calls_per_frame":round(t["classifier_calls_per_frame"],2)}
        out[f"{m}|refresh={rf}"]=row; print(m,rf,row,round(time.time()-t0),"s",flush=True)
Path("results/tier2/refresh_mode.json").write_text(json.dumps(out,indent=1))
