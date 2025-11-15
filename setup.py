from setuptools import setup, find_packages

setup(
    name="bcc_b2_superalloy_generator",
    version="1.0",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    include_package_data=True,
    python_requires=">=3.8",
)
