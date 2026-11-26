"""Opt-in continuous course traversal or observed-frontier exploration."""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from navi_intent_ros.runtime_budget import read_budget, node_overrides
from navi_intent_ros.arrival_contract import arrival_node_overrides
from navi_intent_ros.mount_transform import launch_default


def generate_launch_description():
    share = Path(get_package_share_directory('navi_intent_ros'))
    return LaunchDescription([
        DeclareLaunchArgument('runtime_budget_file', default_value=str(share / 'config/runtime_budget.json')),
        OpaqueFunction(function=_runtime_nodes),
    ])


def _runtime_nodes(context):
    share = Path(get_package_share_directory('navi_intent_ros'))
    budget_path = LaunchConfiguration('runtime_budget_file').perform(context)
    planner_budget, intent_budget = node_overrides(read_budget(budget_path))
    print('Navigation timing budget: ' + str(Path(budget_path).resolve()), flush=True)
    params = LaunchConfiguration('params_file')
    mode = ParameterValue(LaunchConfiguration('mode'), value_type=str)
    use_sim_time = ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)
    return [
        DeclareLaunchArgument('mode', default_value='course', choices=['course', 'explore']),
        DeclareLaunchArgument('config_directory', default_value=str(share / 'config')),
        DeclareLaunchArgument('params_file', default_value=[
            LaunchConfiguration('config_directory'), '/continuous_',
            LaunchConfiguration('mode'), '.yaml']),
        DeclareLaunchArgument('cloud_topic', default_value='/cloud_registered_body'),
        DeclareLaunchArgument('publish_odom_alias', default_value='true'),
        DeclareLaunchArgument('publish_mount_tf', default_value='true'),
        # body -> base_link is the inverse of the measured base_link -> body
        # pose (MID-360 IMU: +0.26 m forward, +0.26 m up, 30 deg down).
        DeclareLaunchArgument('mount_x', default_value=launch_default(0)),
        DeclareLaunchArgument('mount_y', default_value=launch_default(1)),
        DeclareLaunchArgument('mount_z', default_value=launch_default(2)),
        DeclareLaunchArgument('mount_roll', default_value=launch_default(3)),
        DeclareLaunchArgument('mount_pitch', default_value=launch_default(4)),
        DeclareLaunchArgument('mount_yaw', default_value=launch_default(5)),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('debug', default_value='false'),
        DeclareLaunchArgument('debug_directory', default_value='~/.ros/navi_debug'),
        DeclareLaunchArgument('debug_max_bytes', default_value='10485760'),
        DeclareLaunchArgument('debug_keep_files', default_value='10'),
        DeclareLaunchArgument('debug_queue_size', default_value='1024'),
        Node(package='tf2_ros', executable='static_transform_publisher',
            name='navi_intent_odom_alias', output='screen',
            condition=IfCondition(LaunchConfiguration('publish_odom_alias')),
            arguments=['--x', '0', '--y', '0', '--z', '0',
                       '--roll', '0', '--pitch', '0', '--yaw', '0',
                       '--frame-id', 'odom', '--child-frame-id', 'camera_init'],
            parameters=[{'use_sim_time': use_sim_time}]),
        Node(package='tf2_ros', executable='static_transform_publisher',
            name='navi_intent_mount', output='screen',
            condition=IfCondition(LaunchConfiguration('publish_mount_tf')),
            arguments=['--x', LaunchConfiguration('mount_x'),
                       '--y', LaunchConfiguration('mount_y'),
                       '--z', LaunchConfiguration('mount_z'),
                       '--roll', LaunchConfiguration('mount_roll'),
                       '--pitch', LaunchConfiguration('mount_pitch'),
                       '--yaw', LaunchConfiguration('mount_yaw'),
                       '--frame-id', 'body', '--child-frame-id', 'base_link'],
            parameters=[{'use_sim_time': use_sim_time}]),
        Node(package='pointcloud_to_laserscan', executable='pointcloud_to_laserscan_node',
            name='navi_intent_scan', output='screen',
            remappings=[('cloud_in', LaunchConfiguration('cloud_topic')), ('scan', '/navi/scan')],
            parameters=[params, {'use_sim_time': use_sim_time}]),
        # Resolve params_file only after the declarations above have run, then
        # bind both nodes to the same output stopping tolerance automatically.
        OpaqueFunction(function=_planning_and_output_nodes,
            kwargs={'planner_budget': planner_budget, 'intent_budget': intent_budget}),
        Node(package='navi_intent_ros', executable='debug_recorder_node',
            name='navi_debug_recorder', output='screen',
            condition=IfCondition(LaunchConfiguration('debug')),
            parameters=[params, {'use_sim_time': use_sim_time,
                'debug_directory': ParameterValue(LaunchConfiguration('debug_directory'), value_type=str),
                'debug_max_bytes': ParameterValue(LaunchConfiguration('debug_max_bytes'), value_type=int),
                'debug_keep_files': ParameterValue(LaunchConfiguration('debug_keep_files'), value_type=int),
                'debug_queue_size': ParameterValue(LaunchConfiguration('debug_queue_size'), value_type=int),
                'debug_task_mode': mode,
                'debug_params_file': ParameterValue(params, value_type=str)}]),
    ]


def _planning_and_output_nodes(context, *, planner_budget, intent_budget):
    params = LaunchConfiguration('params_file')
    planner_arrival, intent_arrival, contract = arrival_node_overrides(params.perform(context))
    print('Branch arrival contract: ' + contract['reason'], flush=True)
    use_sim_time = ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)
    mode = ParameterValue(LaunchConfiguration('mode'), value_type=str)
    return [
        Node(package='navi_intent_ros', executable='continuous_exploration_node',
            name='navi_intent_planner', output='screen',
            parameters=[params, planner_budget, planner_arrival,
                {'use_sim_time': use_sim_time, 'continuous_task_mode': mode}],
            additional_env={'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}),
        Node(package='navi_intent_ros', executable='intent_node',
            name='navi_intent_output', output='screen',
            parameters=[params, intent_budget, intent_arrival, {'use_sim_time': use_sim_time}]),
    ]
