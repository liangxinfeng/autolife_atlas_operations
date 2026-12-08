import pytest
from autolife_atlas_operations import navigation_logic as nav


def test_first_map_selection(tmp_path,monkeypatch):
    monkeypatch.setattr(nav,'NAV',tmp_path)
    monkeypatch.setattr(nav,'ACTIVE',tmp_path/'config/active_map.yaml')
    nav.ACTIVE.parent.mkdir()
    maps=tmp_path/'maps'
    maps.mkdir()
    with pytest.raises(ValueError,match='没有可读'):
        nav.startup_map()
    (maps/'broken.yaml').write_text('image: missing.png')
    for name in ('site','other'):
        (maps/(name+'.yaml')).write_text('image: grid.png')
    (maps/'grid.png').touch()
    with pytest.raises(ValueError,match='多张'):
        nav.startup_map()
    assert not nav.ACTIVE.exists()
    (maps/'other.yaml').unlink()
    assert nav.startup_map()==str(maps/'site.yaml')
    saved=nav.ACTIVE.read_bytes()
    (maps/'other.yaml').write_text('image: grid.png')
    assert nav.startup_map()==str(maps/'site.yaml')
    assert nav.ACTIVE.read_bytes()==saved
