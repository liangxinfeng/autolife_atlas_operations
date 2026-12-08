"""抓取与任务流程。源码按职责分目录，ROS 与 Python 共用原有模块名。"""
from pathlib import Path as _Path

_source = _Path(__file__).parent
__path__.extend(str(_source / group) for group in (
    'workflow',
    'cleanup',
    'grasp',
    'placement',
    'navigation',
    'perception',
    'motion',
    'poses',
    'teaching',
    'visual_actions',
    'platform_support',
))
