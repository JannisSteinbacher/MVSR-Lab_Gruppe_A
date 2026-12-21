"""
ROS 2 node: measures one run and saves the numbers.

Reads the true robot pose directly from Gazebo and the state of person_stop
from ROS. It publishes nothing, so the true pose cannot reach the driving
nodes. The run starts when the robot first moves and ends when the course is
completed, after `duration` s of simulation time, or with Ctrl+C.

Saved in <output_dir>/run_<date>_seed<seed>/:
    summary.json    the numbers of the run
    trace.csv       pose, speed, state, distances (10 Hz)
    events.csv      collisions, touched lines, emergency stops
    crossings.csv   every crossing: waiting time, duration, smallest gap
    encounters.csv  every time a walker came close
and one row per run in <output_dir>/runs.csv.
"""

import csv
from datetime import datetime
import json
import math
from pathlib import Path
import subprocess
import threading
import time

from ament_index_python.packages import get_package_share_directory
from driving_evaluation.ground_truth import load_line_map, load_walkers
from driving_evaluation.metrics import RunMetrics
from driving_evaluation.summary import write_runs_csv
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.msgs10.server_control_pb2 import ServerControl
from gz.transport13 import Node as GazeboNode
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String
import yaml

TRACE_PERIOD_S = 0.1
START_TIMEOUT_S = 120.0       # simulation time without any movement
POSE_TIMEOUT_S = 180.0        # wall time without a pose before the start
POSE_LOST_S = 20.0            # wall time without a pose during the run
STOP_REQUEST_MS = 2000


def _yaw(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def _git_version(folder):
    """Return the commit the run was made with, '' outside a repository."""
    result = subprocess.run(
        ['git', '-C', str(folder), 'describe', '--always', '--dirty'],
        capture_output=True, text=True, check=False)
    return result.stdout.strip()


def _write_csv(path, rows):
    with open(path, 'w', newline='', encoding='utf-8') as file:
        if rows:
            writer = csv.DictWriter(file, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


class Evaluator(Node):
    """Measures one run (see module doc)."""

    def __init__(self):
        """Load the ground truth and start listening."""
        super().__init__('evaluator')
        self._seed = self.declare_parameter('seed', 1).value
        self._duration = self.declare_parameter('duration', 600.0).value
        output_dir = self.declare_parameter('output_dir',
                                            'evaluation_results').value
        config_file = self.declare_parameter('config_file', '').value
        self._robot = self.declare_parameter('robot_name',
                                             'turtlebot3_burger').value
        world_name = self.declare_parameter('world_name', 'warehouse').value
        self._stop_simulation = self.declare_parameter('stop_simulation',
                                                       False).value

        share = Path(get_package_share_directory('warehouse_world'))
        world_file = share / 'worlds' / 'warehouse.world'
        mesh_file = share / 'models' / 'workcell' / 'meshes' / 'mesh.dae'
        config = yaml.safe_load(Path(config_file).read_text(encoding='utf-8'))
        self._metrics = RunMetrics(load_walkers(world_file),
                                   load_line_map(world_file, mesh_file),
                                   config)

        self._date = datetime.now()
        self._output_dir = Path(output_dir).expanduser().resolve()
        self._run_dir = self._output_dir / (
            f'run_{self._date:%Y%m%d_%H%M%S}_seed{self._seed}')
        self._run_dir.mkdir(parents=True)

        self.end_reason = None
        self._trace = []
        self._state, self._reason = '', ''
        self._first_time = None
        self._events_shown = 0
        self._wall_start = self._last_pose = time.monotonic()
        # Poses arrive in a thread of Gazebo's transport library.
        self._lock = threading.Lock()
        self.create_subscription(String, '/person_stop/state',
                                 self._on_state, 10)
        self.create_timer(0.5, self._on_timer)
        self._gazebo = GazeboNode()
        topic = f'/world/{world_name}/dynamic_pose/info'
        if not self._gazebo.subscribe(Pose_V, topic, self._on_poses):
            raise RuntimeError(f'Cannot subscribe to {topic}')
        self.get_logger().info(f'Measuring, results in {self._run_dir}')

    def _on_state(self, msg):
        # "STATE | mode | reason", see person_stop_node.py
        state, _, rest = msg.data.partition(' | ')
        with self._lock:
            self._state = state
            self._reason = rest.partition(' | ')[2]

    def _on_poses(self, msg):
        for pose in msg.pose:
            if pose.name == self._robot:
                break
        else:
            return
        now = msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9
        with self._lock:
            if self.end_reason is not None:
                return
            self._last_pose = time.monotonic()
            if self._first_time is None:
                self._first_time = now
            row = self._metrics.update(now, pose.position.x, pose.position.y,
                                       _yaw(pose.orientation), self._state,
                                       self._reason)
            if row is not None and (
                    not self._trace or row['time_s']
                    >= self._trace[-1]['time_s'] + TRACE_PERIOD_S - 1e-6):
                self._trace.append(row)
            if self._metrics.completed:
                self.end_reason = 'completed'
            elif self._metrics.elapsed >= self._duration:
                self.end_reason = 'time_limit'
            elif (not self._metrics.started
                    and now - self._first_time > START_TIMEOUT_S):
                self.end_reason = 'never_started'

    def _on_timer(self):
        """Report new events and notice a missing simulation."""
        with self._lock:
            new = self._metrics.events[self._events_shown:]
            self._events_shown += len(new)
            silent = time.monotonic() - self._last_pose
            limit = POSE_TIMEOUT_S if self._first_time is None \
                else POSE_LOST_S
            if self.end_reason is None and silent > limit:
                self.end_reason = 'simulation_lost'
        for event in new:
            self.get_logger().info(
                f"{event['time_s']:.1f} s: {event['event']} {event['detail']}")

    def save(self):
        """Write all files of the run and update runs.csv."""
        with self._lock:
            if self.end_reason is None:
                self.end_reason = 'interrupted'
            metrics = self._metrics
            result = {'run': self._run_dir.name,
                      'date': f'{self._date:%Y-%m-%d %H:%M:%S}',
                      'seed': self._seed,
                      'version': _git_version(self._output_dir),
                      **metrics.summary(self.end_reason)}
        _write_csv(self._run_dir / 'trace.csv', self._trace)
        _write_csv(self._run_dir / 'events.csv', metrics.events)
        _write_csv(self._run_dir / 'crossings.csv', metrics.crossings)
        _write_csv(self._run_dir / 'encounters.csv', metrics.encounters)
        (self._run_dir / 'summary.json').write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + '\n',
            encoding='utf-8')
        write_runs_csv(self._output_dir)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        print(f'Saved in {self._run_dir}', flush=True)

    def stop_simulation(self):
        """
        Stop the Gazebo server, if this launch started it.

        The launch system only stops the shell around Gazebo. A server left
        over would mix its poses and clock into the next run.
        """
        if self._stop_simulation:
            self._gazebo.request('/server_control', ServerControl(stop=True),
                                 ServerControl, Boolean, STOP_REQUEST_MS)


def main(args=None):
    """Measure until the run has ended."""
    rclpy.init(args=args)
    node = Evaluator()
    try:
        while node.end_reason is None:
            rclpy.spin_once(node, timeout_sec=0.5)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.save()
        node.stop_simulation()
        node.destroy_node()
        rclpy.try_shutdown()
