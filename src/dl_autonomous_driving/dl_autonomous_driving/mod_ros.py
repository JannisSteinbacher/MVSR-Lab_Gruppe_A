"""ROS side of the map of dynamics: file storage and RViz display."""

import math
import os
from typing import Optional

from dl_autonomous_driving.map_of_dynamics import MapOfDynamics, TURN_SHARE
from nav_msgs.msg import OccupancyGrid
import numpy as np
from rclpy.node import Node
from visualization_msgs.msg import Marker, MarkerArray

# Map display: at most this often (s).
MOD_DISPLAY_PERIOD_S = 2.0


def declare_storage_parameters(node: Node) -> None:
    """Declare mod.file, mod.save_period and mod.load_on_start."""
    node.declare_parameter('mod.file', '~/.ros/dl_autonomous_driving/'
                                       'map_of_dynamics.json')
    node.declare_parameter('mod.save_period', 60.0)
    node.declare_parameter('mod.load_on_start', False)


class ModStorage:
    """Load the map once the clock runs (if wanted); save it regularly."""

    def __init__(self, node: Node, mod: MapOfDynamics) -> None:
        """Read the storage parameters (declare_storage_parameters)."""
        param = lambda name: node.get_parameter(name).value  # noqa: E731
        self._node = node
        self._mod = mod
        self._file = os.path.expanduser(param('mod.file'))
        self._period = param('mod.save_period')
        self._load = param('mod.load_on_start')
        self._loaded = False
        self._saved = math.nan

    def step(self, now: float) -> None:
        """Call regularly with the (sim) time."""
        if now <= 0.0:
            return
        log = self._node.get_logger()
        if not self._loaded:
            self._loaded = True
            self._saved = now
            if not self._load:
                log.info('map of dynamics: starting empty '
                         '(mod.load_on_start false)')
            elif os.path.exists(self._file):
                try:
                    cells = self._mod.load(self._file, now)
                    log.info(f'map of dynamics: {cells} cells loaded from '
                             f'{self._file}')
                except (OSError, ValueError, KeyError) as error:
                    log.warn(f'map of dynamics not loaded: {error}')
        elif now - self._saved >= self._period:
            self.save(now)

    def save(self, now: float) -> None:
        """Write the map to its file (``now``: sim time)."""
        if not self._loaded or math.isnan(now):
            return
        self._saved = now
        try:
            self._mod.save(self._file, now)
        except OSError as error:
            self._node.get_logger().warn(
                f'map of dynamics not saved: {error}')


class ModDisplay:
    """Heatmap (OccupancyGrid) and walking directions / pauses (markers)."""

    def __init__(self, node: Node, mod: MapOfDynamics,
                 grid_topic: str = '/map_of_dynamics/grid',
                 arrows_topic: str = '/map_of_dynamics/arrows') -> None:
        """Create the publishers."""
        self._node = node
        self._mod = mod
        self._grid_pub = node.create_publisher(OccupancyGrid, grid_topic, 1)
        self._arrow_pub = node.create_publisher(MarkerArray, arrows_topic, 1)
        self._shown = -math.inf

    def step(self, now: float) -> None:
        """Publish every MOD_DISPLAY_PERIOD_S, only while subscribed."""
        if now - self._shown < MOD_DISPLAY_PERIOD_S:
            return
        self._shown = now
        if (self._grid_pub.get_subscription_count() == 0
                and self._arrow_pub.get_subscription_count() == 0):
            return
        messages = self.messages(now)
        if messages is not None:
            self._grid_pub.publish(messages[0])
            self._arrow_pub.publish(messages[1])

    def messages(self, now: float) -> Optional[tuple]:
        """(OccupancyGrid, MarkerArray) of the map, None if it is empty."""
        mod = self._mod
        cells = mod.summary(now)
        if not cells:
            return None
        size = mod.config.cell_size
        centres = np.array([c[0] for c in cells])
        low = np.floor(centres.min(axis=0) / size).astype(int)
        high = np.floor(centres.max(axis=0) / size).astype(int)
        width, height = (high - low + 1).tolist()
        grid = OccupancyGrid()
        grid.header.stamp = self._node.get_clock().now().to_msg()
        grid.header.frame_id = 'odom'
        grid.info.resolution = size
        grid.info.width, grid.info.height = width, height
        grid.info.origin.position.x = float(low[0] * size)
        grid.info.origin.position.y = float(low[1] * size)
        grid.info.origin.orientation.w = 1.0
        data = np.zeros((height, width), np.int8)
        top = max(c[1] for c in cells)
        arrows = MarkerArray(markers=[Marker(action=Marker.DELETEALL)])
        for i, (centre, passes, angle, share) in enumerate(cells):
            ix, iy = (np.floor(centre / size).astype(int) - low).tolist()
            data[iy, ix] = int(round(100.0 * passes / top))
            if share < 0.5 or passes < mod.config.hotspot_passes / 2:
                continue
            arrow = Marker(type=Marker.ARROW, action=Marker.ADD, id=i)
            arrow.header = grid.header
            arrow.ns = 'walking direction'
            arrow.pose.position.x = float(centre[0])
            arrow.pose.position.y = float(centre[1])
            arrow.pose.orientation.z = math.sin(angle / 2.0)
            arrow.pose.orientation.w = math.cos(angle / 2.0)
            arrow.scale.x, arrow.scale.y, arrow.scale.z = size, 0.04, 0.04
            arrow.color.r, arrow.color.g, arrow.color.b = 1.0, 0.5, 0.0
            arrow.color.a = float(min(1.0, 0.3 + 0.7 * share))
            arrows.markers.append(arrow)
        # Learned pause spots: a disc and the range of pause durations.
        radius = mod.config.pause_radius
        for j, spot in enumerate(mod.pause_spots(now)):
            disc = Marker(type=Marker.CYLINDER, action=Marker.ADD,
                          id=len(cells) + 2 * j)
            label = Marker(type=Marker.TEXT_VIEW_FACING, action=Marker.ADD,
                           id=len(cells) + 2 * j + 1)
            for marker in (disc, label):
                marker.header = grid.header
                marker.ns = 'pauses'
                marker.pose.position.x = float(spot.position[0])
                marker.pose.position.y = float(spot.position[1])
                marker.pose.orientation.w = 1.0
                marker.color.r, marker.color.g, marker.color.b = 0.0, 0.8, 1.0
            disc.scale.x = disc.scale.y = 2.0 * radius
            disc.scale.z = 0.02
            disc.color.a = 0.35
            label.pose.position.z = 0.3
            label.scale.z = 0.2
            label.color.a = 1.0
            label.text = (f'pause {spot.shortest:.1f} s' if spot.longest
                          - spot.shortest < 0.1 else
                          f'pause {spot.shortest:.1f}-{spot.longest:.1f} s')
            if spot.turn_share >= TURN_SHARE:
                label.text += ', turns back'
            arrows.markers.extend([disc, label])
        grid.data = data.ravel().tolist()
        return grid, arrows
