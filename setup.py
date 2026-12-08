from pathlib import Path
from setuptools import setup

name = 'autolife_atlas_operations'
share = 'share/' + name

def resource_tree(folder):
    root = Path(folder)
    for directory in sorted([root, *(p for p in root.rglob('*') if p.is_dir())]):
        if any(x in ('__pycache__','.git','.pytest_cache') for x in directory.parts):
            continue
        files = sorted(str(p) for p in directory.iterdir() if p.is_file()
                       and p.suffix not in ('.pyc','.lock'))
        if files:
            yield (f'{share}/{directory.as_posix()}',files)

setup(name=name,version='1.0.0',packages=[name],package_data={name:['*/*.py']},
      data_files=[('share/ament_index/resource_index/packages',['resource/'+name]),
                  (share,['package.xml','start','README.md']),*resource_tree('launch'),
                  *resource_tree('assets'),*resource_tree('deployment'),*resource_tree('docs'),
                  *resource_tree('data/library'),*resource_tree('data/machine')],
      install_requires=['setuptools'],zip_safe=False,
      entry_points={'console_scripts':['atlas_operations = autolife_atlas_operations.entry:main']})
