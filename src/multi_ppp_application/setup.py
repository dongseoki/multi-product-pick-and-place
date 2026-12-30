from setuptools import find_packages, setup

package_name: str = 'multi_ppp_application'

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
    maintainer='dslee',
    maintainer_email='dongseok.lee.log@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'episode_runner = multi_ppp_application.episode_runner:main',
            'task_runner = multi_ppp_application.task_runner:main',
        ],
    },
)
