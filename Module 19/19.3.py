"""Module 19.9 - Commands for development and tests."""

COMMANDS = ["uvicorn src.main:app --reload --port 8000", "pytest tests -v"]
if __name__ == "__main__":
    import subprocess
    import sys

    print("=== FastAPI Development and Test Commands ===", flush=True)
    for command in COMMANDS:
        print(f"$ {command}", flush=True)
    print("\nRunning model tests...", flush=True)
    result = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q"], check=False)
    print(f"Test exit code: {result.returncode}")
    raise SystemExit(result.returncode)
