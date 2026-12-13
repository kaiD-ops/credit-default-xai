"""Run the whole pipeline end-to-end:  python run_pipeline.py [--fast] [--skip-tune]"""
import argparse
import subprocess
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--fast", action="store_true", help="fewer hyperparameter configs (quick, for time pressure)")
ap.add_argument("--skip-tune", action="store_true", help="reuse experiments/cv_*.csv from a previous run")
a = ap.parse_args()

steps = [["-m", "src.data"], ["-m", "src.eda"]]
if not a.skip_tune:
    steps.append(["-m", "src.tune"] + (["--fast"] if a.fast else []))
steps += [["-m", "src.train_final"], ["-m", "src.evaluate_explanations"], ["-m", "src.pin_requirements"]]
for s in steps:
    print(f"\n===== python {' '.join(s)} =====", flush=True)
    if subprocess.call([sys.executable, *s]) != 0:
        sys.exit(f"step failed: {' '.join(s)}")
print("\nDone. Now run:  streamlit run app.py")
