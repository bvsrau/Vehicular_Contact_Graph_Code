from __future__ import annotations
import argparse, json, math, os
from pathlib import Path
from collections import defaultdict, deque
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
    log_loss, accuracy_score, precision_score, recall_score, f1_score,
    roc_curve)
from sklearn.calibration import calibration_curve
import joblib

RADIUS_M = 175.0
LABEL = "survives_3_slots"
BASE_FEATURES = [
    "distance_t_m", "relative_speed_mps", "radial_velocity_mps",
    "abs_radial_velocity_mps", "degree_i", "degree_j", "degree_sum",
    "degree_product", "speed_mps_i", "speed_mps_j", "heading_cosine",
]
FEATURE_GROUPS = {
    "geometry": ["distance_t_m", "relative_speed_mps", "radial_velocity_mps",
                 "abs_radial_velocity_mps"],
    "neighbourhood": ["degree_i", "degree_j", "degree_sum", "degree_product"],
    "motion": ["speed_mps_i", "speed_mps_j", "heading_cosine"],
}

def load_data(data_dir: Path):
    train = pd.read_csv(data_dir / "train_link_survival_examples.csv")
    test = pd.read_csv(data_dir / "test_link_survival_examples.csv")
    traj = pd.read_csv(data_dir / "vehicle_trajectories.csv")
    required = {"scenario","split","seed","time_s","vehicle_i","vehicle_j",
                "distance_t_m","distance_t_plus_1_m","distance_t_plus_2_m",
                "distance_t_plus_3_m",LABEL}
    for name, df in [("train",train),("test",test)]:
        missing = required - set(df.columns)
        if missing: raise ValueError(f"{name} file missing columns: {sorted(missing)}")
        if not set(df[LABEL].dropna().unique()).issubset({0,1}):
            raise ValueError(f"{name} labels must be binary")
        if not (df["distance_t_m"] <= RADIUS_M + 1e-6).all():
            raise ValueError(f"{name} contains an edge outside the configured contact radius")
    return train, test, traj

def make_features(edges: pd.DataFrame, traj: pd.DataFrame) -> pd.DataFrame:
    """Create predictors from current-time endpoint state and current graph only."""
    t = traj[["scenario","split","seed","time_s","vehicle_id","x_m","y_m",
              "vx_mps","vy_mps","speed_mps","heading_rad"]].copy()
    keys = ["scenario","split","seed","time_s"]
    a = t.rename(columns={c:f"{c}_i" for c in ["vehicle_id","x_m","y_m","vx_mps","vy_mps","speed_mps","heading_rad"]})
    b = t.rename(columns={c:f"{c}_j" for c in ["vehicle_id","x_m","y_m","vx_mps","vy_mps","speed_mps","heading_rad"]})
    left = edges.merge(a, left_on=keys+["vehicle_i"], right_on=keys+["vehicle_id_i"], how="left")
    both = left.merge(b, left_on=keys+["vehicle_j"], right_on=keys+["vehicle_id_j"], how="left")
    if both[["x_m_i","x_m_j","vx_mps_i","vx_mps_j"]].isna().any().any():
        raise ValueError("Could not join edge endpoints to trajectory records")
    # Current graph degree is computed only from edges at this snapshot.
    deg = pd.concat([
        edges[keys+["vehicle_i"]].rename(columns={"vehicle_i":"vehicle_id"}),
        edges[keys+["vehicle_j"]].rename(columns={"vehicle_j":"vehicle_id"})
    ]).groupby(keys+["vehicle_id"]).size().rename("degree").reset_index()
    di = deg.rename(columns={"vehicle_id":"vehicle_i","degree":"degree_i"})
    dj = deg.rename(columns={"vehicle_id":"vehicle_j","degree":"degree_j"})
    both = both.merge(di, on=keys+["vehicle_i"], how="left").merge(dj,on=keys+["vehicle_j"],how="left")
    dx = both["x_m_j"].to_numpy()-both["x_m_i"].to_numpy()
    dy = both["y_m_j"].to_numpy()-both["y_m_i"].to_numpy()
    dvx = both["vx_mps_j"].to_numpy()-both["vx_mps_i"].to_numpy()
    dvy = both["vy_mps_j"].to_numpy()-both["vy_mps_i"].to_numpy()
    dist = np.maximum(np.hypot(dx,dy),1e-8)
    radial = (dx*dvx+dy*dvy)/dist
    both["relative_speed_mps"] = np.hypot(dvx,dvy)
    both["radial_velocity_mps"] = radial
    both["abs_radial_velocity_mps"] = np.abs(radial)
    both["degree_sum"] = both["degree_i"]+both["degree_j"]
    both["degree_product"] = both["degree_i"]*both["degree_j"]
    both["heading_cosine"] = np.cos(both["heading_rad_i"]-both["heading_rad_j"])
    return both

def metric_row(y, p, scenario="overall", model="hist_gradient_boosting"):
    p=np.clip(np.asarray(p),1e-7,1-1e-7); y=np.asarray(y).astype(int)
    return {"scenario":scenario,"model":model,"n":len(y),
        "roc_auc":roc_auc_score(y,p) if len(np.unique(y))==2 else np.nan,
        "pr_auc":average_precision_score(y,p),
        "brier":brier_score_loss(y,p),"log_loss":log_loss(y,p,labels=[0,1]),
        "accuracy":accuracy_score(y,p>=0.5),
        "precision":precision_score(y,p>=0.5,zero_division=0),
        "recall":recall_score(y,p>=0.5,zero_division=0),
        "f1":f1_score(y,p>=0.5,zero_division=0)}

def fit_and_evaluate(train_f, test_f, out: Path):
    features=BASE_FEATURES
    ytr=train_f[LABEL].astype(int); yte=test_f[LABEL].astype(int)
    model=HistGradientBoostingClassifier(max_iter=140,learning_rate=0.08,max_leaf_nodes=15,
        l2_regularization=1.0,random_state=42)
    model.fit(train_f[features],ytr)
    p=model.predict_proba(test_f[features])[:,1]
    test_out=test_f[["scenario","split","seed","time_s","vehicle_i","vehicle_j",LABEL]].copy()
    test_out["predicted_survival_probability"]=p
    test_out.to_csv(out/"link_predictions_test.csv",index=False)
    rows=[metric_row(yte,p)]
    # Constant training prevalence baseline, scenario-specific prevalence estimated on training only.
    for sc,idx in test_f.groupby("scenario").groups.items():
        ix=np.asarray(list(idx)); ys=yte.loc[ix]; ps=p[ix]
        rows.append(metric_row(ys,ps,sc))
        prev=float(ytr[train_f["scenario"].eq(sc)].mean())
        rows.append(metric_row(ys,np.full(len(ys),prev),sc,"train_prevalence_baseline"))
    rows.append(metric_row(yte,np.full(len(yte),float(ytr.mean())),model="global_prevalence_baseline"))
    pd.DataFrame(rows).to_csv(out/"link_prediction_metrics.csv",index=False)
    joblib.dump({"model":model,"features":features},out/"link_survival_model.joblib")
    return model, p

def ablations(train_f,test_f,out:Path):
    ytr=train_f[LABEL].astype(int); yte=test_f[LABEL].astype(int)
    specs={"full":BASE_FEATURES,
           "without_geometry":FEATURE_GROUPS["neighbourhood"]+FEATURE_GROUPS["motion"],
           "without_neighbourhood":FEATURE_GROUPS["geometry"]+FEATURE_GROUPS["motion"],
           "without_motion":FEATURE_GROUPS["geometry"]+FEATURE_GROUPS["neighbourhood"]}
    rows=[]
    for name,cols in specs.items():
        m=HistGradientBoostingClassifier(max_iter=140,learning_rate=.08,max_leaf_nodes=15,
            l2_regularization=1.0,random_state=42)
        m.fit(train_f[cols],ytr); p=m.predict_proba(test_f[cols])[:,1]
        rows.append(metric_row(yte,p,model=name))
        for sc,idx in test_f.groupby("scenario").groups.items():
            ix=np.asarray(list(idx)); rows.append(metric_row(yte.loc[ix],p[ix],sc,name))
    pd.DataFrame(rows).to_csv(out/"ablation_metrics.csv",index=False)

def bounded_path(adj, src, dst, max_hops=4, budget=500, min_p=0.01):
    """Bounded best-first simple path search minimizing sum(-log p)."""
    import heapq
    heap=[(0.0,0,[src],[ ])]; expanded=0
    while heap and expanded<budget:
        cost,hops,path,edge_path=heapq.heappop(heap)
        node=path[-1]
        if node==dst: return edge_path,expanded
        if hops>=max_hops: continue
        expanded+=1
        for nxt,(prob,label) in adj.get(node,{}).items():
            if nxt in path or prob<min_p: continue
            heapq.heappush(heap,(cost-math.log(max(prob,1e-8)),hops+1,path+[nxt],edge_path+[(node,nxt)]))
    return None,expanded

def bfs_path(adj,src,dst,max_hops=8):
    q=deque([(src,[src],[])])
    seen={src}
    while q:
        node,path,ep=q.popleft()
        if node==dst: return ep
        if len(ep)>=max_hops: continue
        for nxt in sorted(adj.get(node,{})):
            if nxt not in seen:
                seen.add(nxt); q.append((nxt,path+[nxt],ep+[(node,nxt)]))
    return None

def route_proxy(test_f, p, out:Path, max_snapshots=None, pairs_per_snapshot=12, max_hops=4, budget=500):
    d=test_f[["scenario","seed","time_s","vehicle_i","vehicle_j",LABEL]].copy()
    d["p"]=p
    # Deterministic snapshot groups; each edge is a currently active geometric contact.
    records=[]
    groups=list(d.groupby(["scenario","seed","time_s"],sort=True))
    if max_snapshots is not None: groups=groups[:max_snapshots]
    for (scenario,seed,time_s),g in groups:
        adj=defaultdict(dict)
        nodes=set()
        for r in g.itertuples(index=False):
            i,j=str(r.vehicle_i),str(r.vehicle_j); nodes.update([i,j])
            adj[i][j]=(float(r.p),int(getattr(r,LABEL)))
            adj[j][i]=(float(r.p),int(getattr(r,LABEL)))
        nodes=sorted(nodes)
        if len(nodes)<2: continue
        # Fixed deterministic pseudo-random pairs; excludes identical endpoints.
        rng=np.random.default_rng(int(seed)*100000+int(time_s)*100+sum(map(ord,scenario)))
        allpairs=[(nodes[i],nodes[j]) for i in range(len(nodes)) for j in range(i+1,len(nodes))]
        if len(allpairs)>pairs_per_snapshot:
            chosen=rng.choice(len(allpairs),size=pairs_per_snapshot,replace=False)
            pairs=[allpairs[int(k)] for k in sorted(chosen)]
        else: pairs=allpairs
        for src,dst in pairs:
            for method in ["hop_count","bounded_survival"]:
                if method=="hop_count":
                    path=bfs_path(adj,src,dst,max_hops=max_hops+4); expanded=np.nan
                else:
                    path,expanded=bounded_path(adj,src,dst,max_hops=max_hops,budget=budget)
                if path is None:
                    records.append({"scenario":scenario,"seed":seed,"time_s":time_s,
                        "source":src,"destination":dst,"method":method,"route_found":0,
                        "route_hops":np.nan,"route_survives_3_slots":0,"path_probability":0.0,
                        "expanded_nodes":expanded})
                else:
                    probs=[adj[a][b][0] for a,b in path]
                    labels=[adj[a][b][1] for a,b in path]
                    records.append({"scenario":scenario,"seed":seed,"time_s":time_s,
                        "source":src,"destination":dst,"method":method,"route_found":1,
                        "route_hops":len(path),"route_survives_3_slots":int(all(x==1 for x in labels)),
                        "path_probability":float(np.prod(probs)),"expanded_nodes":expanded})
    detail=pd.DataFrame(records)
    detail.to_csv(out/"route_proxy_details.csv",index=False)
    if detail.empty: return
    summary=detail.groupby(["scenario","method"]).agg(
        trials=("route_found","size"),route_found_fraction=("route_found","mean"),
        contact_slot_survival_fraction=("route_survives_3_slots","mean"),
        mean_hops=("route_hops","mean"),mean_path_probability=("path_probability","mean"),
        mean_expanded_nodes=("expanded_nodes","mean")).reset_index()
    summary.to_csv(out/"route_proxy_metrics.csv",index=False)

def plots(test_f,p,out:Path):
    figdir=out/"figures"; figdir.mkdir(exist_ok=True)
    # ROC curves
    plt.figure(figsize=(7,5))
    for sc,idx in test_f.groupby("scenario").groups.items():
        ix=np.asarray(list(idx)); y=test_f.loc[ix,LABEL].astype(int)
        if y.nunique()<2: continue
        fpr,tpr,_=roc_curve(y,p[ix]); auc=roc_auc_score(y,p[ix])
        plt.plot(fpr,tpr,label=f"{sc} (AUC={auc:.3f})")
    plt.plot([0,1],[0,1],"k--",linewidth=1); plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("Held-out link-survival ROC"); plt.legend(); plt.tight_layout()
    plt.savefig(figdir/"roc_by_scenario.png",dpi=220); plt.close()
    # Calibration
    plt.figure(figsize=(7,5))
    for sc,idx in test_f.groupby("scenario").groups.items():
        ix=np.asarray(list(idx)); y=test_f.loc[ix,LABEL].astype(int)
        frac,mean=calibration_curve(y,p[ix],n_bins=10,strategy="quantile")
        plt.plot(mean,frac,marker="o",label=sc)
    plt.plot([0,1],[0,1],"k--",linewidth=1); plt.xlabel("Mean predicted probability"); plt.ylabel("Observed survival fraction")
    plt.title("Held-out probability calibration"); plt.legend(); plt.tight_layout()
    plt.savefig(figdir/"calibration_by_scenario.png",dpi=220); plt.close()
    met=pd.read_csv(out/"link_prediction_metrics.csv")
    sm=met[(met.model=="hist_gradient_boosting")&(met.scenario!="overall")]
    plt.figure(figsize=(7,5)); plt.bar(sm.scenario,sm.brier)
    plt.ylabel("Brier score (lower is better)"); plt.title("Held-out Brier score by scenario")
    plt.tight_layout(); plt.savefig(figdir/"brier_by_scenario.png",dpi=220); plt.close()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data-dir",default="data",type=Path)
    ap.add_argument("--output-dir",default="results",type=Path)
    ap.add_argument("--max-route-snapshots",type=int,default=None)
    ap.add_argument("--pairs-per-snapshot",type=int,default=12)
    ap.add_argument("--max-hops",type=int,default=4)
    ap.add_argument("--search-budget",type=int,default=500)
    args=ap.parse_args(); args.output_dir.mkdir(parents=True,exist_ok=True)
    train,test,traj=load_data(args.data_dir)
    train_f=make_features(train,traj); test_f=make_features(test,traj)
    # Preserve row indices for alignment with predictions and route grouping.
    train_f=train_f.reset_index(drop=True); test_f=test_f.reset_index(drop=True)
    model,p=fit_and_evaluate(train_f,test_f,args.output_dir)
    ablations(train_f,test_f,args.output_dir)
    route_proxy(test_f,p,args.output_dir,args.max_route_snapshots,args.pairs_per_snapshot,args.max_hops,args.search_budget)
    plots(test_f,p,args.output_dir)
    config={"dataset":"synthetic reconstruction; not original manuscript data",
        "contact_radius_m":RADIUS_M,"prediction_horizon_snapshots":3,
        "train_seeds":"101-106","test_seeds":"201-210",
        "model":"HistGradientBoostingClassifier","features":BASE_FEATURES,
        "route_pair_sampling":"deterministic uniform sample from active nodes per snapshot",
        "pairs_per_snapshot":args.pairs_per_snapshot,"max_hops":args.max_hops,
        "search_budget":args.search_budget,"max_route_snapshots":args.max_route_snapshots,
        "interpretation":"route contact-slot survival proxy; not packet delivery"}
    (args.output_dir/"run_config.json").write_text(json.dumps(config,indent=2))
    print(f"Completed. Results: {args.output_dir.resolve()}")

if __name__=="__main__": main()
