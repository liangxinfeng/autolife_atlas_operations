from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([Node(package='autolife_atlas_operations', executable='atlas_operations', output='screen')])
