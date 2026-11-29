from setuptools import setup

package_name = 'yellow_line_unet'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/models', ['models/yellow_lines_unet.pt']),
        ('share/' + package_name + '/launch', ['launch/spur_folgen.launch.py']),
        # Plain scripts with '#!/usr/bin/env python3' so the active conda env is used.
        ('lib/' + package_name, ['scripts/collect', 'scripts/train', 'scripts/detect', 'scripts/relabel',
                                   'scripts/kantenerkennung', 'scripts/spur_folgen']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Alexander Scheidl',
    description='U-Net segmentation of yellow floor lines.',
    license='BSD-3-Clause',
)
