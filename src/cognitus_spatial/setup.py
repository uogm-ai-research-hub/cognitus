from setuptools import setup

package_name = "cognitus_spatial"

setup(
    name=package_name,
    version="4.0.0",
    packages=[package_name],
    package_data={package_name: ["data/*.tsv"]},
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools", "numpy", "scipy", "opencv-python-headless", "numba"],
    zip_safe=True,
    maintainer="Erhan Arslan",
    maintainer_email="erhanarslan.cse@gmail.com",
    description="Spatial relationship modelling engines srm-v1, srm-v2 and srm-v3 (ROS-independent core)",
    license="MIT",
    tests_require=["pytest"],
    entry_points={"console_scripts": []},
)
