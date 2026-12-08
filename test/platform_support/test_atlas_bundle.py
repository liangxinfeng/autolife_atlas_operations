import json
from pathlib import Path
import runpy
import pytest
from autolife_atlas_operations.bundle_layout import location, navigation_map_path, reset_bundle
from autolife_atlas_operations.core import atomic_json
from autolife_atlas_operations.task_session import open_session

def test_field_libraries_and_runtime_have_independent_owners(tmp_path, monkeypatch):
    monkeypatch.delenv('ATLAS_FOREIGN_RUNTIME', raising=False)
    root=tmp_path/'new bundle'
    (root/'assets/defaults').mkdir(parents=True)
    for group in ('machine','library','runtime'):
        (root/'data'/group).mkdir(parents=True)
    poses=location(root,'data/fixed_actions/manual_reset_pose.json')
    assert reset_bundle(poses)==root
    assert poses==root/'data/library/fixed_actions/manual_reset_pose.json'
    for relative,group in [('target_offsets.json','machine'),('task_flows.json','library'),
                           ('last_reset_plan.json','runtime')]:
        path=location(root,'data/'+relative)
        assert path==root/'data'/group/relative
        atomic_json(path,{'round':1});atomic_json(path,{'round':2})
        assert json.loads(path.read_text())=={'round':2}
    run,warning=open_session(root)
    assert run.parent==root/'data/runtime/sessions' and not warning

def test_saved_navigation_map_follows_new_workspace(monkeypatch,tmp_path):
    nav=tmp_path/'remote workspace/control_center_navigation'
    monkeypatch.setenv('NAVIGATION_ROOT',str(nav))
    assert navigation_map_path('/previous/src/control_center_navigation/maps/site/demo.yaml')==str(nav/'maps/site/demo.yaml')
    assert navigation_map_path('/user/maps/demo.yaml')=='/user/maps/demo.yaml'


def test_navigation_package_discovery(tmp_path):
    locate = runpy.run_path(str(Path(__file__).resolve().parents[2] / 'deployment/resolve_navigation.py'))['locate']
    ws = tmp_path / 'robot workspace'
    def package(path):
        path.mkdir(parents=True)
        (path / 'package.xml').write_text('<package><name>control_center_navigation</name></package>')
        return path
    installed = package(ws / 'install/share/control_center_navigation')
    assert locate(ws) == installed
    for relative in ('navigation', 'suite/nav module', 'suite/platform/components/nav module'):
        src = package(ws / 'src' / relative)
        assert locate(ws) == src
        (src / 'COLCON_IGNORE').touch()
    active = package(ws / 'src/current/nav')
    other = package(ws / 'src/previous/nav')
    with pytest.raises(ValueError, match='同名'):
        locate(ws)
    cache = ws / 'build/control_center_navigation/CMakeCache.txt'
    cache.parent.mkdir(parents=True)
    cache.write_text(f'CMAKE_HOME_DIRECTORY:INTERNAL={active}\n')
    assert locate(ws) == active
    assert locate(ws, str(other)) == other
    cache.write_text('CMAKE_HOME_DIRECTORY:INTERNAL=/old-workspace/no-longer-present\n')
    with pytest.raises(ValueError, match='同名'):
        locate(ws)
