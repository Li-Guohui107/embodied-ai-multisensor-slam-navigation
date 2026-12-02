from pathlib import Path
import sys, json
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from embodied_slam.simulation import run_simulation

if __name__=="__main__":
    fused=run_simulation(seed=11,use_ekf=True)
    odom=run_simulation(seed=11,use_ekf=False)
    fig,ax=plt.subplots(figsize=(8,5))
    for name,res in [("EKF fused",fused),("odometry only",odom)]:
        n=min(len(res["true"]),len(res["estimated"]))
        e=((res["true"][:n,:2]-res["estimated"][:n,:2])**2).sum(axis=1)**0.5
        ax.plot(e,label=name)
    ax.set_xlabel("simulation step"); ax.set_ylabel("position error (m)")
    ax.set_title("Localization ablation: EKF fusion vs odometry only")
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    fig.savefig(ROOT/"results"/"ablation.png",dpi=220); plt.close(fig)
    report={"ekf_fused":fused["metrics"],"odometry_only":odom["metrics"]}
    (ROOT/"results"/"ablation_metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))
