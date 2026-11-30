"""Run the whole WindshieldIQ data pipeline in order.

python run_all.py
Then: streamlit run app/app.py
(Vision and maintenance models are trained separately after you download their datasets.)
"""
import subprocess
import sys

STEPS = ["src/simulate.py", "src/validate.py", "dashboards/export_for_bi.py",
         "spc/spc_python.py", "spc/capability_study.py", "packing/mixed_packing.py", "mrp/mrp.py"]

for step in STEPS:
    print(f"\n=== {step} ===")
    subprocess.run([sys.executable, step], check=True)
print("\nDone. Start the app with:  streamlit run app/app.py")
