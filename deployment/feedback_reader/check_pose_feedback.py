"""Exercise the pose page's pre-motion reader with a subscriber and read-only clients."""
import argparse
import time

from autolife_shelf_grasp_306.pose_feedback_read import PoseFeedbackRead
from autolife_shelf_grasp_306.runtime_identity import identity
from autolife_shelf_grasp_306.teaching_feedback import FeedbackState, create_monitor


class ReadOnlyNode:
    def __init__(self, monitor, state):
        self.create_client = monitor.create_client
        self.destroy_client = monitor.destroy_client
        self.state = state

    def _is_feedback_fresh(self):
        return self.state.fresh() and not self.state.lost

    @property
    def _current(self):
        return self.state.values

    @property
    def _feedback_monotonic(self):
        return self.state.stamp


def main():
    import rclpy
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeat', type=int, default=1)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error('--repeat must be positive')
    state = FeedbackState()
    monitor = create_monitor(int(identity().robot_id), state)
    node = ReadOnlyNode(monitor, state)
    try:
        for i in range(args.repeat):
            start = time.monotonic()
            reader = PoseFeedbackRead(node)
            try:
                while True:
                    rclpy.spin_once(monitor, timeout_sec=.015)
                    values = reader.poll()
                    if values is not None:
                        print(f'Read {i+1}: {len(values)} measured axes confirmed by live feedback in {time.monotonic()-start:.2f}s', flush=True)
                        break
            finally:
                reader.close()
    finally:
        monitor.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
