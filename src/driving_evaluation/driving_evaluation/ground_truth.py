"""
True positions of the walkers and the yellow lines, from the world files.

Gazebo publishes no pose for actors, so a walker's position is computed from
its script in the world file. The yellow lines are the faces with the
material "Yellow" in the warehouse mesh.
"""

import math
import xml.etree.ElementTree as ET

import cv2
import numpy as np

RESOLUTION = 0.01      # m per pixel of the line map
MARGIN = 2.0           # m around the outermost lines
FLOOR_HEIGHT = 0.02    # faces above this (m) are no floor lines
COLLADA = '{http://www.collada.org/2005/11/COLLADASchema}'


class Walker:
    """A scripted person: position in the world at a simulation time."""

    def __init__(self, name, delay, times, points):
        """Store the way points; times (s) must be ascending."""
        self.name = name
        self._delay = delay
        self._times = np.asarray(times, float)
        self._points = np.asarray(points, float)

    def position(self, sim_time):
        """
        Return x, y (m).

        With tension 1.0 Gazebo's spline has zero velocity at every way
        point: the walker accelerates and brakes (3u^2 - 2u^3) instead of
        moving at constant speed.
        """
        t = max(sim_time - self._delay, 0.0) % self._times[-1]
        i = int(np.searchsorted(self._times, t, side='right')) - 1
        u = (t - self._times[i]) / (self._times[i + 1] - self._times[i])
        blend = u * u * (3.0 - 2.0 * u)
        return (1.0 - blend) * self._points[i] + blend * self._points[i + 1]


def load_walkers(world_file):
    """Read all scripted actors of a world file."""
    walkers = []
    for actor in ET.parse(world_file).getroot().iter('actor'):
        script = actor.find('script')
        trajectory = script.find('trajectory')
        if float(trajectory.get('tension', 0.0)) != 1.0:
            raise ValueError(f"{actor.get('name')}: only tension 1.0 is "
                             'supported (see Walker.position)')
        times, points = [], []
        for waypoint in trajectory.findall('waypoint'):
            times.append(float(waypoint.findtext('time')))
            points.append([float(v) for v in
                           waypoint.findtext('pose').split()[:2]])
        walkers.append(Walker(actor.get('name'),
                              float(script.findtext('delay_start', '0')),
                              times, points))
    return walkers


class LineMap:
    """Top view of the yellow lines with the distance to the nearest one."""

    def __init__(self, triangles):
        """Draw the triangles (N x 3 x 2, world frame, m) into a grid."""
        points = triangles.reshape(-1, 2)
        self._origin = points.min(axis=0) - MARGIN
        width, height = np.ceil(
            (points.max(axis=0) + MARGIN - self._origin) / RESOLUTION
        ).astype(int)
        grid = np.zeros((height, width), np.uint8)
        for triangle in (triangles - self._origin) / RESOLUTION:
            cv2.fillConvexPoly(grid, np.round(triangle).astype(np.int32), 1)
        self._is_line = grid > 0
        self._distance = RESOLUTION * cv2.distanceTransform(
            1 - grid, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)

    def _cells(self, points):
        cells = np.floor((np.asarray(points) - self._origin) / RESOLUTION)
        limit = np.array(self._is_line.shape[::-1]) - 1
        return np.clip(cells, 0, limit).astype(int)

    def clearance(self, points):
        """Return the smallest distance (m) of the points to a line."""
        cells = self._cells(points)
        return float(self._distance[cells[:, 1], cells[:, 0]].min())

    def side_distance(self, x, y, direction, reach):
        """Return the distance (m) to the first line that way, or None."""
        steps = np.arange(0.0, reach, RESOLUTION)
        ray = np.array([x, y]) + steps[:, None] * np.array(
            [math.cos(direction), math.sin(direction)])
        cells = self._cells(ray)
        hits = np.flatnonzero(self._is_line[cells[:, 1], cells[:, 0]])
        return float(steps[hits[0]]) if hits.size else None


def load_line_map(world_file, mesh_file):
    """Build the line map from the warehouse mesh and its pose in the world."""
    world = ET.parse(world_file).getroot().find('world')
    model = world.find("model[@name='workcell']")
    offset = np.array([float(v) for v in model.findtext('pose').split()[:2]])

    root = ET.parse(mesh_file).getroot()
    mesh = root.find(
        f".//{COLLADA}geometry[@id='WorkCell-mesh']/{COLLADA}mesh")
    matrix = np.array(root.find(
        f".//{COLLADA}node[@name='WorkCell']/{COLLADA}matrix"
    ).text.split(), float).reshape(4, 4)
    positions = np.array(mesh.find(
        f".//{COLLADA}source[@id='WorkCell-mesh-positions']"
        f'/{COLLADA}float_array').text.split(), float).reshape(-1, 3)
    positions = positions @ matrix[:3, :3].T + matrix[:3, 3]

    faces = mesh.find(f"{COLLADA}triangles[@material='Yellow-material']")
    inputs = len(faces.findall(f'{COLLADA}input'))
    index = np.array(faces.findtext(f'{COLLADA}p').split(), int)
    triangles = positions[index.reshape(-1, 3, inputs)[:, :, 0]]
    floor = np.abs(triangles[:, :, 2]).max(axis=1) < FLOOR_HEIGHT
    return LineMap(triangles[floor][:, :, :2] + offset)
