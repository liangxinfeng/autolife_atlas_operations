import os
from types import SimpleNamespace
from unittest.mock import Mock
from autolife_atlas_operations import gui_environment as gui


def test_restart_uses_desktop_input_without_overwriting_a_choice(monkeypatch):
    monkeypatch.setenv('DISPLAY',':98')
    monkeypatch.setenv('QT_QPA_PLATFORM','xcb')
    monkeypatch.delenv('QT_IM_MODULE',raising=False)
    monkeypatch.delenv('XMODIFIERS',raising=False)
    read=Mock(return_value=SimpleNamespace(stdout=b'QT_IM_MODULE=ibus\nXMODIFIERS=@im=ibus\nOTHER=x\n'))
    monkeypatch.setattr(gui.subprocess,'run',read)
    gui.inherit_input_method()
    assert (os.environ['QT_IM_MODULE'],os.environ['XMODIFIERS'])==('ibus','@im=ibus')
    monkeypatch.setenv('QT_IM_MODULE','fcitx')
    gui.inherit_input_method()
    assert os.environ['QT_IM_MODULE']=='fcitx' and read.call_count==1


def test_headless_preview_does_not_change_input(monkeypatch):
    monkeypatch.setenv('QT_QPA_PLATFORM','offscreen')
    monkeypatch.delenv('QT_IM_MODULE',raising=False)
    read=Mock()
    monkeypatch.setattr(gui.subprocess,'run',read)
    gui.inherit_input_method()
    read.assert_not_called()
