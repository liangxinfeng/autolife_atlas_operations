"""Service-local module overlay. All unrelated imports use the vendor installation."""
import hashlib
import importlib.abc
import importlib.util
import multiprocessing
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
BASE = Path(sys.prefix) / 'lib/python3.12/site-packages/autolife_robot_arm'
HASHES = {
    'main': 'b845ebecbadae70a27563f23772c33624b40a52b0c37e04af9119c40b6945398',
    'process_worker': '6f27f81f3ba44f244c9a31dd3f2aae096de0beaf8bc8d61edcaa692123af2cb8',
}

class ArmModules(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        parent, _, name = fullname.rpartition('.')
        if parent == 'autolife_robot_arm' and name in HASHES:
            return importlib.util.spec_from_file_location(fullname, ROOT / (name + '.py'))
        return None

def compatible():
    try:
        return all(hashlib.sha256((BASE / (name+'.py')).read_bytes()).hexdigest()==sha for name,sha in HASHES.items())
    except OSError:
        return False

if compatible():
    sys.meta_path.insert(0, ArmModules())
else:
    print('343 arm extension: vendor base changed; starting original vendor modules.',file=sys.stderr,flush=True)

def verify_imports():
    from autolife_robot_arm import main,process_worker
    assert Path(main.__file__)==ROOT/'main.py'
    assert Path(process_worker.__file__)==ROOT/'process_worker.py'
    import autolife_robot_arm
    assert Path(autolife_robot_arm.__file__).resolve().parent==BASE.resolve()
    from autolife343_ext import migration_sync_bridge,feedback
    print('Verified vendor package and both scoped modules',flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['--verify']:
        verify_imports()
        child=multiprocessing.get_context('spawn').Process(target=verify_imports)
        child.start();child.join(20)
        if child.is_alive():
            child.terminate();child.join()
            raise RuntimeError('Spawned import test timed out')
        if child.exitcode!=0:raise RuntimeError('Spawned import test failed')
    elif len(sys.argv)==1:
        from autolife_robot_arm.main import main
        main()
    else:
        raise SystemExit('Unexpected service arguments')
