import subprocess
import sys
import os

def run_script(script_path):
    print(f"\n{'='*50}\nRunning {script_path}...\n{'='*50}")
    # Use the current python executable to run the scripts
    result = subprocess.run([sys.executable, script_path], capture_output=False)
    if result.returncode != 0:
        print(f"Error running {script_path}. Exiting.")
        sys.exit(result.returncode)

if __name__ == "__main__":
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' # Suppress TF warnings
    
    scripts = [
        "src/data_processing.py",
        "src/feature_engineering.py",
        "src/model_training.py"
    ]
    
    for script in scripts:
        run_script(script)
        
    print("\nPipeline executed successfully! You can now start the API server using:")
    print("uvicorn src.api:app --reload")
