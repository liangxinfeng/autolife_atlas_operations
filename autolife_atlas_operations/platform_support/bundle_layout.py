"""Atlas installation paths and data ownership."""
import os
from pathlib import Path

PACKAGE = 'autolife_atlas_operations'
MACHINE = {'settings.json','grip_settings.json','target_offsets.json','tactile_grip.json',
           'grasp_speed.json','navigation_ab.json'}
LIBRARY = {'interaction_prompts.json','fixed_actions','task_flows.json','auto_task_settings.json','cleanup_types.json',
           'voices','voice_settings.json','products.json','examples','history','demo_settings.json'}

def bundle_root():
    if os.environ.get('ATLAS_ROOT'):
        return Path(os.environ['ATLAS_ROOT']).expanduser().resolve()
    root = Path(__file__).resolve().parents[2]
    if (root/'assets/defaults/grasp.yaml').is_file():
        return root
    from ament_index_python.packages import get_package_share_directory
    share = Path(get_package_share_directory(PACKAGE))
    source = share / '.atlas-source'
    if source.is_symlink():
        if not (source / 'start').is_file():
            raise FileNotFoundError(f'Atlas 源目录已移动，请在新版目录重新运行 ./deploy：{source.resolve()}')
        return source.resolve()
    return share

def location(root, relative):
    root = Path(root)
    # Read legacy fixtures and old flat libraries with their original layout.
    if not (root/'assets/defaults').is_dir():
        return root/relative
    key = Path(relative)
    if key.is_absolute() or '..' in key.parts:
        raise ValueError(f'Expected a relative resource path: {key}')
    prefix, *rest = key.parts
    if prefix == 'data':
        name = rest[0] if rest else 'products.json'
        group = 'machine' if name in MACHINE else 'library' if name in LIBRARY else 'runtime'
        robot = os.environ.get('ROBOT_ID', '')
        if group == 'runtime' and robot.isdecimal() and os.environ.get('ATLAS_FOREIGN_RUNTIME') == f'robot-{robot}':
            return root.joinpath('data', group, f'robot-{robot}', *rest)
        return root.joinpath('data', group, *rest)
    if prefix in ('urdf','meshes'):
        return root/'assets/robot/s3'/key
    if prefix == 'config':
        return root.joinpath('assets/defaults', *rest)
    if prefix == 'models':
        return root/'assets'/key
    return root/key

def reset_bundle(path):
    directory = Path(path).parent
    if directory.parent.name == 'library' and directory.parent.parent.name == 'data':
        return directory.parents[2]
    return directory.parents[1]

def navigation_map_path(value):
    saved = Path(value)
    nav = os.environ.get('NAVIGATION_ROOT')
    if nav and saved.is_absolute() and 'control_center_navigation' in saved.parts:
        relative = saved.parts[saved.parts.index('control_center_navigation') + 1:]
        if relative and relative[0] == 'maps':
            return str(Path(nav).joinpath(*relative))
    return str(value)
