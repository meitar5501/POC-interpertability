"""Run preprocessing through the package stage."""
import sys

from rhomax2.cli import main

if __name__ == "__main__":
    main(["preprocess", "--through", "package", *sys.argv[1:]])
