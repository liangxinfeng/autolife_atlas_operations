"""348 navigation comparison profile. Read once at process import; default off."""
from autolife_atlas_operations.bundle_layout import bundle_root, location
import json
from pathlib import Path

PROFILE_PATH = location(bundle_root(), 'data/navigation_ab.json')
def _load():
    try:
        value = json.loads(PROFILE_PATH.read_text(encoding='utf-8'))
        return (value.get('profile') == 'task_navigation_compare_v1'
                and value.get('enabled') is True)
    except (OSError, ValueError, TypeError, AttributeError):
        return False
ISOLATE_TASK_NAVIGATION = _load()
