"""Create a READY dataset from the input CSV."""
import sys

from rhomax2.cli import main

if __name__ == "__main__":
    main(["preprocess", *sys.argv[1:]])
