"""Occlusion debug profile: original intent output, without the added map guard."""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from navi_intent_ros.mount_transform import launch_default


def generate_launch_description():
    share = Path(get_package_share_directory('navi_intent_ros'))
    params = LaunchConfiguration('params_file')
    use_sim_time = ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)
    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=str(share / 'config/course_layout.yaml')),
        DeclareLaunchArgument('cloud_topic', default_value='/cloud_registered_body'),
        DeclareLaunchArgument('publish_odom_alias', default_value='true'),
        DeclareLaunchArgument('publish_mount_tf', default_value='true'),
        DeclareLaunchArgument('mount_x', default_value=launch_default(0)),
        DeclareLaunchArgument('mount_y', default_value=launch_default(1)),
        DeclareLaunchArgument('mount_z', default_value=launch_default(2)),
        DeclareLaunchArgument('mount_roll', default_value=launch_default(3)),
        DeclareLaunchArgument('mount_pitch', default_value=launch_default(4)),
        DeclareLaunchArgument('mount_yaw', default_value=launch_default(5)),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        Node(
            package='tf2_ros', executable='static_transform_publisher',
            name='navi_intent_odom_alias', output='screen',
            condition=IfCondition(LaunchConfiguration('publish_odom_alias')),
            arguments=['--x', '0', '--y', '0', '--z', '0',
                       '--roll', '0', '--pitch', '0', '--yaw', '0',
                       '--frame-id', 'odom', '--child-frame-id', 'camera_init'],
            parameters=[{'use_sim_time': use_sim_time}],
        ),
        Node(
            package='tf2_ros', executable='static_transform_publisher',
            name='navi_intent_mount', output='screen',
            condition=IfCondition(LaunchConfiguration('publish_mount_tf')),
            # Inverse of the measured base_link -> MID-360 IMU pose.
            arguments=['--x', LaunchConfiguration('mount_x'),
                       '--y', LaunchConfiguration('mount_y'),
                       '--z', LaunchConfiguration('mount_z'),
                       '--roll', LaunchConfiguration('mount_roll'),
                       '--pitch', LaunchConfiguration('mount_pitch'),
                       '--yaw', LaunchConfiguration('mount_yaw'),
                       '--frame-id', 'body', '--child-frame-id', 'base_link'],
            parameters=[{'use_sim_time': use_sim_time}],
        ),
        Node(
            package='pointcloud_to_laserscan', executable='pointcloud_to_laserscan_node',
            name='navi_intent_scan', output='screen',
            remappings=[('cloud_in', LaunchConfiguration('cloud_topic')), ('scan', '/navi/scan')],
            parameters=[params, {'use_sim_time': use_sim_time}],
        ),
        Node(
            package='navi_intent_ros', executable='course_exploration_node',
            name='navi_intent_planner', output='screen',
            parameters=[params, {'use_sim_time': use_sim_time}],
            additional_env={'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'},
        ),
        Node(
            package='navi_intent_ros', executable='intent_node',
            name='navi_intent_output', output='screen',
            parameters=[params, {'use_sim_time': use_sim_time}],
        ),
    ])
