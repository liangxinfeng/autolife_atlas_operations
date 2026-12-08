"""Locate the active ROS navigation package without assuming a source layout."""
import os
from pathlib import Path
import sys
from xml.etree import ElementTree

PACKAGE = 'control_center_navigation'


def is_navigation(directory):
    try:
        return ElementTree.parse(directory / 'package.xml').findtext('name', '').strip() == PACKAGE
    except (OSError, ElementTree.ParseError):
        return False


def locate(workspace, override=None):
    if override:
        directory = Path(override).expanduser().resolve()
        if is_navigation(directory):
            return directory
        raise ValueError(f'指定的导航路径未提供 {PACKAGE}：{directory}')

    source = workspace / 'src'
    cache = workspace / 'build' / PACKAGE / 'CMakeCache.txt'
    if cache.is_file():
        for line in cache.read_text(errors='replace').splitlines():
            if line.startswith('CMAKE_HOME_DIRECTORY:INTERNAL='):
                directory = Path(line.split('=', 1)[1])
                if directory.is_absolute() and is_navigation(directory) and directory.resolve().is_relative_to(source.resolve()):
                    return directory.resolve()

    matches = set()
    visited = set()
    for current, dirs, files in os.walk(source, followlinks=True):
        directory = Path(current)
        real = directory.resolve()
        if real in visited or any(mark in files for mark in ('COLCON_IGNORE', 'AMENT_IGNORE', 'CATKIN_IGNORE')):
            dirs.clear()
            continue
        visited.add(real)
        if 'package.xml' in files:
            if is_navigation(directory):
                matches.add(real)
            dirs.clear()
        else:
            dirs[:] = [d for d in dirs if not d.startswith('.') and d not in ('build', 'install', 'log', '__pycache__')]
    if len(matches) == 1:
        return matches.pop()
    if matches:
        raise ValueError('存在多个同名导航源码，请用 ATLAS_NAVIGATION_ROOT 指定：' + '，'.join(map(str, sorted(matches))))

    for prefix in (workspace / 'install' / PACKAGE, workspace / 'install'):
        installed = prefix / 'share' / PACKAGE
        if is_navigation(installed):
            return installed.resolve()
    raise FileNotFoundError(f'{workspace} 中未找到 ROS 包 {PACKAGE}')


def resolve(root, env):
    if env.get('ATLAS_WORKSPACE'):
        candidates = [Path(env['ATLAS_WORKSPACE']).expanduser()]
    else:
        candidates = [p for p in (root, *root.parents) if (p / 'src').is_dir()]
        if env.get('V6_PLATFORM_ROOT'):
            candidates.append(Path(env['V6_PLATFORM_ROOT']))
        candidates.append(Path.home() / 'ros2_ws')
    for workspace in dict.fromkeys(p.resolve() for p in candidates):
        try:
            return workspace, locate(workspace, env.get('ATLAS_NAVIGATION_ROOT'))
        except FileNotFoundError:
            continue
    raise ValueError('找不到导航工作区，请核对 ATLAS_WORKSPACE：' + '，'.join(map(str, candidates)))


if __name__ == '__main__':
    try:
        print(*resolve(Path(sys.argv[1]).resolve(), os.environ), sep='\n')
    except (OSError, ValueError) as error:
        sys.exit(str(error))
