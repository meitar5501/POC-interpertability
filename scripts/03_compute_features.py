"""Run preprocessing through the features stage."""
import sys

from rhomax2.cli import main

if __name__ == "__main__":
    main(["preprocess", "--through", "features", *sys.argv[1:]])
