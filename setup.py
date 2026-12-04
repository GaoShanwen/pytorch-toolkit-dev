from setuptools import find_packages, setup

setup(
    name="isaac-wam",
    version="0.1.0",
    description="Minimal Isaac Lab simulation foundation for WAM and future GR00T2 workflows",
    python_requires=">=3.12,<3.13",
    packages=find_packages(include=("local_lib", "local_lib.*")),
    license="Apache-2.0",
)
