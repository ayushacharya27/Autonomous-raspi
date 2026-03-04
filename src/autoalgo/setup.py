from setuptools import find_packages, setup

package_name = 'autoalgo'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='auto-algo',
    maintainer_email='auto-algo@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
	    'rgb_node = autoalgo.rgb_node:main',
        'latent_node = autoalgo.latent_classifier_node:main',
        'serial_node = autoalgo.serial_node:main',
        ],
    },
)
