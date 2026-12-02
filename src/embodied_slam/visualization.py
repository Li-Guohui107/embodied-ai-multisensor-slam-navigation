from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def save_results(result,out_dir):
    out=Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    world=result["world"]; true=result["true"]; est=result["estimated"]; grid=result["grid"]
    fig,ax=plt.subplots(figsize=(11,8))
    ax.set_xlim(0,world.width); ax.set_ylim(0,world.height); ax.set_aspect("equal")
    for x1,y1,x2,y2 in world.rectangles:
        ax.add_patch(plt.Rectangle((x1,y1),x2-x1,y2-y1,color="dimgray",alpha=.85))
    ax.imshow(grid.grid,origin="lower",extent=[0,world.width,0,world.height],
              cmap="Greys",vmin=-2,vmax=3,alpha=.55)
    ax.plot(true[:,0],true[:,1],label="ground truth",lw=2)
    ax.plot(est[:,0],est[:,1],"--",label="EKF estimate",lw=1.5)
    ax.scatter(*result["goal"],marker="*",s=180,label="goal")
    ax.scatter(*true[0,:2],marker="o",s=55,label="start")
    for lm in world.landmarks: ax.scatter(lm[0],lm[1],marker="+",s=45)
    for ob in world.dynamic_obstacles:
        ax.add_patch(plt.Circle(ob["center"],ob["radius"],color="tab:orange",alpha=.7))
    ax.set_title("Multi-sensor fusion SLAM and autonomous navigation")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.grid(alpha=.15); ax.legend(loc="upper left")
    fig.tight_layout(); fig.savefig(out/"navigation_overview.png",dpi=220); plt.close(fig)

    fig,ax=plt.subplots(figsize=(8,7))
    ax.imshow(grid.grid,origin="lower",extent=[0,world.width,0,world.height],
              cmap="Greys",vmin=-2,vmax=3)
    ax.set_title("LiDAR occupancy grid"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.set_aspect("equal"); fig.tight_layout()
    fig.savefig(out/"occupancy_map.png",dpi=220); plt.close(fig)

    fig,ax=plt.subplots(figsize=(9,4.5))
    err=np.linalg.norm(true[:,:2]-est[:,:2],axis=1)
    ax.plot(err,lw=1.8); ax.set_title("Localization position error")
    ax.set_xlabel("simulation step"); ax.set_ylabel("position error (m)")
    ax.grid(alpha=.25); fig.tight_layout()
    fig.savefig(out/"trajectory_comparison.png",dpi=220); plt.close(fig)
