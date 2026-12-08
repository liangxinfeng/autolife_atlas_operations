"""任务抓取与单次抓取使用相同起点模式；不发运动指令。"""
from autolife_atlas_operations.bundle_layout import location
import yaml


def requires_reset(root):
    path=location(root, 'config/grasp.yaml')
    if not path.exists():return True
    return bool(yaml.safe_load(path.read_text('utf-8')).get('require_reset_before_grasp',True))
