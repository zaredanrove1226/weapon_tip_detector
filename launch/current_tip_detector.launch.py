#!/usr/bin/env python3

import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource

from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('weapon_tip_detector')

    config_file = os.path.join(
        pkg_share,
        'config',
        'current_tip_detector.yaml'
    )

    current_slot_id = LaunchConfiguration('current_slot_id')
    reference_field_side = LaunchConfiguration('reference_field_side')

    declare_current_slot_id = DeclareLaunchArgument(
        'current_slot_id',
        default_value='4',
        description='Current weapon tip slot id. Valid range: 1~6.'
    )

    declare_reference_field_side = DeclareLaunchArgument(
        'reference_field_side',
        default_value='red',
        description='Reference fallback field side. Supported values: red or blue.'
    )

    realsense_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory('realsense2_camera'),
                'launch',
                'rs_launch.py'
            )
        )
    )

    current_tip_detector_node = Node(
        package='weapon_tip_detector',
        executable='current_tip_detector_node_refactored',
        name='current_tip_detector_node',
        output='screen',
        parameters=[
            config_file,
            {
                'current_slot_id': current_slot_id,
                'reference_field_side': reference_field_side,
            }
        ],
    )

    return LaunchDescription([
        declare_current_slot_id,
        declare_reference_field_side,
        realsense_launch,
        current_tip_detector_node,
    ])
