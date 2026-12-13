"""Run preprocessing through the structures stage."""
import sys

from rhomax2.cli import main

if __name__ == "__main__":
    main(["preprocess", "--through", "structures", *sys.argv[1:]])
