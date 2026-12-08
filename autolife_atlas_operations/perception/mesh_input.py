"""Locate the 367 snapshot's collision meshes without changing saved URDF identities."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET


@contextmanager
def mesh_input(urdf):
    """Give native geometry loaders a readable URDF for the duration of loading."""
    source = Path(urdf).resolve()
    root = ET.parse(source)
    changed = False
    share = None
    for mesh in root.iter('mesh'):
        name = mesh.get('filename', '')
        path = Path(name)
        if not path.is_absolute() or path.is_file():
            continue
        # The exported vendor model referenced the V5 package by its old
        # checkout name. Only relocate that package's named mesh collection.
        if len(path.parts) < 4 or path.parts[-4:-1] != ('openarmx_teleop_vr_v5', 'meshes', 'robot_v3_1'):
            continue
        if share is None:
            from ament_index_python.packages import get_package_share_directory
            share = Path(get_package_share_directory('openarmx_teleop_vr_306_v5'))
        asset = share.joinpath(*path.parts[-3:])
        if not asset.is_file():
            raise FileNotFoundError(f'缺少抓取模型网格：{asset}')
        mesh.set('filename', str(asset))
        changed = True
    if not changed:
        yield source
        return
    # A temporary URDF has a different parent. Preserve relative references
    # in custom models that combine them with the snapshot's absolute paths.
    for mesh in root.iter('mesh'):
        name = mesh.get('filename', '')
        if name and '://' not in name and not Path(name).is_absolute():
            mesh.set('filename', str(source.parent / name))
    with TemporaryDirectory(prefix='grasp-mesh-') as folder:
        resolved = Path(folder) / source.name
        root.write(resolved, encoding='utf-8', xml_declaration=True)
        yield resolved
