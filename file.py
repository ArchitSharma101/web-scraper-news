# This file has been refactored into a modular pipeline.
# Run the pipeline using: python pipeline.py

from pipeline import run_pipeline

if __name__ == "__main__":
    keywords = ["AI in healthcare", "climate change", "cybersecurity"]
    df_result, ml_result = run_pipeline(keywords)
    print("Pipeline completed")
