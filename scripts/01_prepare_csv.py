"""Run preprocessing through the prepare stage."""
import sys

from rhomax2.cli import main

if __name__ == "__main__":
    main(["preprocess", "--through", "prepare", *sys.argv[1:]])
