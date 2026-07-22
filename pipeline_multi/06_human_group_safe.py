"""[6-multi] 안전 28명만으로 인간 집단 정확도(가림수준별 평균±SEM)."""
import glob, csv, numpy as np, pandas as pd
import config_multi as C
def main():
    files=sorted(glob.glob(str(C.BEHAVIORAL_DIR/"sub-*.csv")))
    safe_ids={f"sub-{s}" for s in C.SAFE_SUBJECTS}|{s for s in C.SAFE_SUBJECTS}
    recs=[]
    for f in files:
        rows=list(csv.DictReader(open(f)))
        if not rows: continue
        sub=str(rows[0].get("Sub", f.split("/")[-1].replace(".csv","")))
        # 안전목록 필터 (Sub 열이 '1','01','sub-01' 등 다양할 수 있어 유연 비교)
        num=''.join(ch for ch in sub if ch.isdigit()).lstrip("0") or "0"
        if f"{int(num):02d}" not in C.SAFE_SUBJECTS: continue
        for o in (10,70,90):
            sel=[r for r in rows if r["occlusion_level"].replace("%","")==str(o)]
            if not sel: continue
            acc=np.mean([1 if r["Keypress_Score"]=="1" else 0 for r in sel])
            recs.append({"sub":sub,"occlusion":o,"accuracy":acc})
    df=pd.DataFrame(recs); n=df["sub"].nunique()
    grp=df.groupby("occlusion")["accuracy"].agg(["mean","sem"]).reset_index()
    print(f"[인간 안전집단 n={n}]"); print(grp.to_string(index=False))
    df.to_csv(C.OUT_DIR/"human_per_subject_safe.csv",index=False)
    grp.to_csv(C.OUT_DIR/"human_group_safe.csv",index=False)
if __name__=="__main__": main()
