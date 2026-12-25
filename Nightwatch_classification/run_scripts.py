import subprocess
import sys

scripts = [
    #"slice_data_city.py",
    "run_experiment_Mantis_Chronos_class.py",
    #"anomaly_detection.py",
    #"anomaly_classification_logdrop.py",
    #"anomaly_classification_chronos.py",
    "run_full_pipeline.py"
]

for script in scripts:
    print(f"\n=== Running {script} ===")

    result = subprocess.run([sys.executable, script])

    if result.returncode != 0:
        print(f"❌ {script} failed")
    else:
        print(f"✅ {script} completed")

print("\nFinished running all scripts.")