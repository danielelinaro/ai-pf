
import os
import sys
from pathlib import Path
import numpy.linalg as LA
from pfcommon import parse_sparse_matrix_file

if __name__ == "__main__":
    progname = os.path.basename(sys.argv[0])
    if len(sys.argv) == 1 or sys.argv[1] in ("-h", "--help"):
        print(f"usage: {progname} [-h | --help] file | dir")
        sys.exit(0)

    path = Path(sys.argv[1])
    if not path.exists():
        print(f"{progname}: {path}: no such file or directory")
        sys.exit(1)

    if path.is_dir():
        fname = path / "Amat.mtl"
        if not fname.exists():
            print(f"{progname}: directory '{path}' does not contain Amat.mtl.")
            sys.exit(1)
    else:
        fname = path

    A = parse_sparse_matrix_file(fname)
    eig, _ = LA.eig(A)
    print(eig.real.max())
