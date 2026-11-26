from glob import glob
from setuptools import find_packages, setup


package_name = 'navi_intent_ros'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=('tests',)),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'LICENSE', 'NOTICE']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml') + glob('config/*.json')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='navi maintainers',
    maintainer_email='maintainers@example.com',
    description='Standalone frontier planning and body-relative navigation intent output.',
    license='Apache-2.0',
    entry_points={'console_scripts': [
        'exploration_node = navi_intent_ros.exploration_node:main',
        'intent_node = navi_intent_ros.intent_node:main',
        'course_exploration_node = navi_intent_ros.course_exploration_node:main',
        'continuous_exploration_node = navi_intent_ros.continuous_exploration_node:main',
        'debug_recorder_node = navi_intent_ros.debug_recorder_node:main',
        'guarded_intent_node = navi_intent_ros.guarded_intent_node:main',
    ]},
)
