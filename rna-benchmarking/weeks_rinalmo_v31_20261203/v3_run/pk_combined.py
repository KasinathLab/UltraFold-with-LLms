"""Entry point for the locked fusion-in-rescue follow-up."""
import runpy
import sys

if __name__=="__main__":
    sys.argv.append("--combined")
    runpy.run_module("pk_ablation",run_name="__main__")
