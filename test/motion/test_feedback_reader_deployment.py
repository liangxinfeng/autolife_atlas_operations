from pathlib import Path
from types import SimpleNamespace
import runpy
import pytest

from autolife_atlas_operations.feedback_refresh import GroupRead, matches_measured


def test_missing_endpoint_and_sensor_failure_are_distinct():
    batch = GroupRead({'neck': SimpleNamespace(service_is_ready=lambda: False),
                       'left_arm': SimpleNamespace(service_is_ready=lambda: True)}, None)
    batch.errors['left_arm'] = '传感器未返回'
    message = str(batch.unavailable())
    assert '未发现只读刷新服务：neck' in message
    assert 'left_arm / 传感器未返回' in message


def test_invalid_feedback_cannot_match_measured():
    assert not matches_measured({'joint': float('nan')}, {'joint': 1.0})
    assert not matches_measured({}, {'joint': 1.0})
    assert matches_measured({'joint': 1.1}, {'joint': 1.0})


def test_worker_hook_is_idempotent_and_preserves_other_work(tmp_path, monkeypatch):
    source = Path(__file__).resolve().parents[2]/'deployment/feedback_reader'
    installer = runpy.run_path(str(source/'install_feedback_reader.py'))
    target = tmp_path/'vendor';target.mkdir()
    monkeypatch.setenv('HOME', str(tmp_path))
    args = 'TOPIC_NODE_ID, config, shared_state_manager, mod_names, publish_whole_body, shutdown_event'
    base = (f'def run_mod_motor_mp_control({args}):\n'
            '    from autolife_robot_arm.arm_vr_control_service import mod_motor_mp_control\n'
            f'    mod_motor_mp_control({args})\n')
    worker = target/'process_worker.py';worker.write_text(base)
    adapter = source/'migration_feedback_refresh.py'
    installer['install'](target,adapter,False)
    assert worker.read_text() == base and not (target/adapter.name).exists()
    installer['install'](target,adapter,True)
    installer['install'](target,adapter,True)
    assert worker.read_text().count('install(mod_names, TOPIC_NODE_ID)') == 1
    worker.write_text(base.replace('    from ', '    other_setup()\n    from '))
    with pytest.raises(ValueError):
        installer['install'](target,adapter,True)
