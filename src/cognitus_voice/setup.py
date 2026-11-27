from glob import glob

from setuptools import setup

package_name = "cognitus_voice"

setup(
    name=package_name,
    version="1.0.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Erhan Arslan",
    maintainer_email="erhanarslan.cse@gmail.com",
    description="Offline speech for COGNITUS: Piper TTS with a robot voice, faster-whisper STT",
    license="MIT",
    tests_require=["pytest"],
    entry_points={"console_scripts": ["tts_node = cognitus_voice.tts_node:main", "stt_node = cognitus_voice.stt_node:main"]},
)
