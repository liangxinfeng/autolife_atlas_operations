"""The cleanup region is defined in the RGB image for both recognition and point enrollment."""
import numpy as np


def is_table_surface(item, tables):
    """Reject a second label for the table itself, not an item resting on it."""
    mask = item.get('mask')
    if mask is None:
        return False
    mask = np.asarray(mask, dtype=bool)
    area = np.count_nonzero(mask)
    if not area:
        return False
    for table in tables:
        surface = table.get('mask')
        if surface is None or surface.shape != mask.shape:
            continue
        # Both regions must describe nearly the same silhouette. A small
        # wrapper fully contained by a tabletop only matches in one direction.
        overlap = np.count_nonzero(mask & surface)
        if overlap >= .90 * max(area, np.count_nonzero(surface)):
            return True
    return False


def overlaps_table(item, tables):
    left,top,right,bottom=item['box']
    return any(min(right,x1)>max(left,x0) and min(bottom,y1)>max(top,y0)
               for x0,y0,x1,y1 in (table['box'] for table in tables))
