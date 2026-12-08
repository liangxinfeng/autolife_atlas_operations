"""Start the same leased application from ROS and the desktop."""
import os
import sys
from .bundle_layout import bundle_root

def main():
    start = str(bundle_root() / 'start')
    os.execv(start, [start, *sys.argv[1:]])
