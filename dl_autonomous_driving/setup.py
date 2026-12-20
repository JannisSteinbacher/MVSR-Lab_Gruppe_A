from glob import glob

from setuptools import find_packages, setup

package_name = 'dl_autonomous_driving'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        # YOLO weights are downloaded by install.sh before the build.
        ('share/' + package_name + '/models', glob('models/*.pt')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Jannis Steinbacher',
    maintainer_email='jannissteinbacher@gmail.com',
    description='Camera-based deep-learning autonomous driving (MVSR Lab).',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'person_detector = dl_autonomous_driving.person_detector_node:main',
            'person_stop = dl_autonomous_driving.person_stop_node:main',
            'person_at_stairs = '
            'dl_autonomous_driving.person_at_stairs_node:main',
        ],
    },
)
