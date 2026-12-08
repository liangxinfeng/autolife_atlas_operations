"""Measured footprints and TCP offsets saved with earlier grasp plans."""
import numpy as np
from scipy.spatial import ConvexHull
from .bottle import horizontal_basis
from .object_extent import bbox



def merged_footprint(products,centers,center,up):
    points=np.concatenate([np.asarray(p['footprint_vertices_torso'])+c-center for p,c in zip(products,centers)])
    u,v,n=horizontal_basis(up);xy=points@np.column_stack([u,v])
    return points[ConvexHull(xy).vertices].tolist()


def prism(product):
    vertices=np.asarray(product['measured_footprint_torso'],float)
    axes,extent=bbox(product);up=axes[:,2]
    if vertices.ndim!=2 or vertices.shape[1]!=3 or len(vertices)<3 or len(vertices)>256 or not np.isfinite(vertices).all():
        raise ValueError('物体轮廓数据无效')
    # Re-centre the hull vertically, retaining conservative whole-object height.
    vertices=vertices-(vertices@up)[:,None]*up
    p=np.r_[vertices-up*extent[2]/2,vertices+up*extent[2]/2]
    n=len(vertices);i=np.arange(n);j=(i+1)%n
    edges=np.r_[np.c_[i,j],np.c_[i+n,j+n],np.c_[i,i+n]]
    return p,edges


def held_tcp(grasp,physical_tcp):
    """Use the saved centre offset, not today's arm orientation or new vision."""
    if 'physical_tcp' not in grasp:return np.asarray(physical_tcp)
    physical=np.asarray(grasp['physical_tcp']);virtual=np.asarray(grasp['tcp'])
    offset=np.asarray(grasp['product']['object_center_offset_wrist'])
    footprint=grasp['product'].get('measured_footprint_torso')
    # Legacy plans without an outline used contacts within 60 mm. For a
    # measured outline, longitudinal and lateral centering may come from
    # distinct vertices; bound both, including any in-object height shift.
    radius=.08
    if footprint is not None:
        mesh_radius=float(np.linalg.norm(prism(grasp['product'])[0],axis=1).max())
        radius=np.hypot(mesh_radius,mesh_radius)
    if (physical.shape!=(3,) or virtual.shape!=(3,) or offset.shape!=(3,) or
        not np.isfinite(virtual).all() or not np.allclose(physical,physical_tcp,atol=1e-7) or
        not np.allclose(virtual,physical+offset,atol=1e-7) or np.linalg.norm(offset)>radius+1.e-6):
        raise ValueError('局部夹取中心偏移记录不一致，请勿继续放置')
    return virtual
