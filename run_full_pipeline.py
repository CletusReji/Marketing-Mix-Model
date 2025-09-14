# run_full_pipeline.py
import subprocess
import sys

def run_cmd(cmd):
    print("Running:", cmd)
    res = subprocess.run([sys.executable] + cmd.split(), check=True)
    return res

if __name__ == "__main__":
    run_cmd("run_stage1.py")
    run_cmd("run_stage2.py")
    print("Pipeline finished. Check artifacts/ for outputs.")
