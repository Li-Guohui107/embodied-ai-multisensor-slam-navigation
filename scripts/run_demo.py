from pathlib import Path
import json, sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from embodied_slam.simulation import run_simulation
from embodied_slam.visualization import save_results

if __name__=="__main__":
    result=run_simulation()
    out=ROOT/"results"
    save_results(result,out)
    (out/"metrics.json").write_text(json.dumps(result["metrics"],indent=2),encoding="utf-8")
    print(json.dumps(result["metrics"],indent=2))
    print(f"\nFigures and metrics saved to: {out}")
