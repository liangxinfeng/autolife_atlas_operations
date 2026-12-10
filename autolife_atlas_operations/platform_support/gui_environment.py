"""Select PyQt's desktop plugins after OpenCV imports its bundled Qt environment."""
import os
import subprocess
from pathlib import Path

def inherit_input_method():
    """GUI restarts may inherit an SSH environment instead of the logged-in desktop."""
    if (os.environ.get('QT_IM_MODULE') or not os.environ.get('DISPLAY') or
            os.environ.get('QT_QPA_PLATFORM', 'xcb') not in ('', 'xcb')):
        return
    xim = os.environ.get('XMODIFIERS', '')
    if not xim:
        try:
            result = subprocess.run(['systemctl','--user','show-environment'], capture_output=True,
                                    timeout=1, check=True)
        except (OSError,subprocess.SubprocessError):
            return
        for line in result.stdout.decode(errors='replace').splitlines():
            key,sep,value = line.partition('=')
            if sep and key in ('QT_IM_MODULE','XMODIFIERS') and value:
                os.environ.setdefault(key,value)
        xim = os.environ.get('XMODIFIERS','')
    if xim.startswith('@im=') and xim[4:] in ('ibus','fcitx','fcitx5'):
        os.environ.setdefault('QT_IM_MODULE',xim[4:])


def configure_qt_plugins():
    from PyQt5.QtCore import QLibraryInfo
    plugins = Path(QLibraryInfo.location(QLibraryInfo.PluginsPath))
    if not (plugins / 'platforms' / 'libqxcb.so').is_file():
        raise RuntimeError('PyQt xcb platform plugin is missing: ' + str(plugins))
    for key in ('QT_QPA_PLATFORM_PLUGIN_PATH', 'QT_QPA_FONTDIR'):
        if '/cv2/qt/' in os.environ.get(key, '').replace('\\', '/'):
            os.environ.pop(key, None)
    os.environ['QT_QPA_PLATFORM_PLUGIN_PATH'] = str(plugins / 'platforms')
    inherit_input_method()
    return str(plugins)
