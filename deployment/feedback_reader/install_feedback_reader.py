"""Install the read-only protocol-2 adapter in the vendor motor worker. No restart."""
import argparse
import ast
import fcntl
import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import tempfile


def worker_source(source):
    tree = ast.parse(source)
    worker, = [node for node in tree.body if isinstance(node, ast.FunctionDef)
               and node.name == 'run_mod_motor_mp_control']
    args = [arg.arg for arg in worker.args.args]
    if args[:4] != ['TOPIC_NODE_ID', 'config', 'shared_state_manager', 'mod_names']:
        raise ValueError('Unrecognized motor worker signature')
    lines = source.splitlines(keepends=True)
    newline = '\r\n' if '\r\n' in source else '\n'
    module = 'autolife_robot_arm.migration_feedback_refresh'
    body = worker.body
    existing = [s for s in body if isinstance(s, ast.ImportFrom) and s.module == module]
    if existing:
        if (existing != [body[0]] or len(body)<2 or ast.unparse(body[1]) != 'install(mod_names, TOPIC_NODE_ID)'
                or ast.unparse(body[0]) != f'from {module} import install'):
            raise ValueError('Unknown existing feedback-reader integration')
        return source
    entry = 'from autolife_robot_arm.arm_vr_control_service import mod_motor_mp_control'
    if len(body) != 2 or ast.unparse(body[0]) != entry or ast.unparse(body[1]) != 'mod_motor_mp_control(' + ', '.join(args) + ')':
        raise ValueError('Motor worker differs from the supported SDK. Existing code was preserved.')
    index = body[0].lineno - 1
    lines[index:index] = [f'    from {module} import install{newline}', f'    install(mod_names, TOPIC_NODE_ID){newline}']
    return ''.join(lines)


def write_atomic(dest, data, mode):
    fd, name = tempfile.mkstemp(dir=dest.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
            os.fchmod(f.fileno(), mode)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, dest)
    finally:
        Path(name).unlink(missing_ok=True)


def install(package, adapter, apply):
    worker = package/'process_worker.py'
    target = package/'migration_feedback_refresh.py'
    if worker.is_symlink() or target.is_symlink():
        raise ValueError('Expected regular vendor files')
    data = adapter.read_bytes()
    if hashlib.sha256(data.replace(b'\r\n', b'\n')).hexdigest() != READER_SHA256:
        raise ValueError('Unexpected adapter content')
    compile(data, str(target), 'exec')
    old = worker.read_bytes()
    new = worker_source(old.decode()).encode()
    compile(new, str(worker), 'exec')
    if target.exists() and target.read_bytes().replace(b'\r\n',b'\n') != data.replace(b'\r\n',b'\n'):
        raise ValueError('Existing vendor reader differs. Review it before installing.')
    if old == new and target.is_file():
        print('Motor worker already includes the feedback reader')
        return
    if not apply:
        print('Compatible motor worker; run with --apply to install the missing reader')
        return
    parent = Path.home()/'.local/state/autolife-feedback-reader'
    parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (parent/'install.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if worker.read_bytes() != old:
            raise RuntimeError('Motor worker was modified concurrently; retry the check')
        if target.exists() and target.read_bytes().replace(b'\r\n', b'\n') != data.replace(b'\r\n', b'\n'):
            raise RuntimeError('Reader was modified concurrently')
        backup = Path(tempfile.mkdtemp(dir=parent, prefix='before-'))
        shutil.copy2(worker, backup/worker.name)
        if target.exists():
            shutil.copy2(target, backup/target.name)
        else:
            write_atomic(target, data, 0o644)
        if new != old:
            write_atomic(worker, new, worker.stat().st_mode & 0o777)
        print('Reader installed. Original files:', backup)


READER_SHA256 = 'c90fd4080be036328e0be0e9c961052a6ff5784120e822b402ab2f31b57e6de7'

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    pkg = importlib.util.find_spec('autolife_robot_arm')
    if pkg is None or not pkg.submodule_search_locations:
        parser.error('Run with the Python interpreter used by arm-control-service')
    install(Path(next(iter(pkg.submodule_search_locations))),
            Path(__file__).with_name('migration_feedback_refresh.py'), args.apply)
