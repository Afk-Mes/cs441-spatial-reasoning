import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from examiner.mesh import prepare_asset

for asset in ('binder_notebook', 'bleach_bottle'):
    prepare_asset(pathlib.Path(sys.argv[sys.argv.index('--') + 1]), asset)
