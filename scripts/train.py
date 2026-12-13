"""Fit a spectral checkpoint using only a READY dataset."""
import sys

from rhomax2.cli import main

if __name__ == "__main__":
    main(["train-spectral", *sys.argv[1:]])
