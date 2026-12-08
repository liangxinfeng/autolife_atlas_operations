"""Validate the coordinate chain used to teach a visual reference."""
from functools import lru_cache
import json
import hashlib
from pathlib import Path
import re
import xml.etree.ElementTree as ET


def coordinate_chain(raw):
    robot=ET.fromstring(raw)
    # ModelGeometry.frames uses joint transforms and link topology.
    # tool_transform derives the TCP from finger and wrist link frames.
    links=sorted(link.attrib['name'] for link in robot.findall('link'))
    joints=[ET.canonicalize(ET.tostring(j,encoding='unicode'),strip_text=True)
            for j in robot.findall('joint')]
    return links,joints



# Archived teaching geometry and its verified S3 successor. Repackaging XML
# preserves this signature. Moving a camera, pad, TCP or changing a mimic does not.
LEGACY_TO_S3 = ('0d0cb92dbabfefd11df7d385a385304fe26e2b5d283e6099b9fcf7d3e9ce5b19',
                '6370c3007fcdc1c1561cb8ee622a5d36d8e3d17073f145789922e76c67ef8bd3')


@lru_cache(maxsize=12)
def geometry_signature(raw):
    links,joints=coordinate_chain(raw)
    canonical=json.dumps([links,sorted(joints)],separators=(',',':')).encode()
    return hashlib.sha256(canonical).hexdigest()


def compatible_models(old,current):
    source,target=geometry_signature(old),geometry_signature(current)
    return source==target or (source,target)==LEGACY_TO_S3


def relative_for_model(bound,reference_model,geometry):
    from .pose_geometry import ModelGeometry
    import numpy as np
    source=bound.get('tool_model_sha256',reference_model)
    check_reference_model(dict(frame=geometry.root,model_sha256=source),geometry)
    path=Path(geometry.path)
    if hashlib.sha256(path.read_bytes()).hexdigest()==source:return bound['relative_tcp']
    previous=ModelGeometry(path.parent/'reference_models'/(source+'.urdf'))
    side=bound['side']
    return np.asarray(bound['relative_tcp'])@np.linalg.inv(previous.tool_transform(side))@geometry.tool_transform(side)


def check_reference_model(meta,geometry):
    current=Path(geometry.path).read_bytes()
    source=meta['model_sha256']
    if meta.get('frame')!=geometry.root:
        raise ValueError('参照坐标系已改变，请重新记录')
    if hashlib.sha256(current).hexdigest()==source:return
    if not isinstance(source,str) or not re.fullmatch('[a-f0-9]{64}',source):
        raise ValueError('参照模型摘要无效')
    archive=Path(geometry.path).parent/'reference_models'/(source+'.urdf')
    if archive.is_file():
        old=archive.read_bytes()
        if hashlib.sha256(old).hexdigest()==source and compatible_models(old,current):
            return
    raise ValueError('本机模型的参照坐标链无法验证，请重新记录参照')
