from glob import glob

from setuptools import find_packages, setup

package_name = 'driving_evaluation'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Jannis Steinbacher',
    maintainer_email='jannissteinbacher@gmail.com',
    description='Measures evaluation runs of the autonomous driving system.',
    license='MIT',
    entry_points={
        'console_scripts': [
            'evaluator = driving_evaluation.evaluator_node:main',
            'summary = driving_evaluation.summary:main',
        ],
    },
)
