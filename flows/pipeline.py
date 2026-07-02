#!/usr/bin/env python3
"""
Prefect Pipeline Orchestration
==============================
Orchestrates the full MLOps pipeline:
1. Pull latest data from DVC
2. Reproduce DVC pipeline (preprocess → train → evaluate)
3. Build Docker image
4. Launch containers

Usage:
    python flows/pipeline.py
"""

from prefect import flow, task
import subprocess


@task
def sync_git_and_dvc():
    """Pull latest data and models from DVC remote."""
    subprocess.run(["git", "fetch", "--all"], check=True)
    subprocess.run(["dvc", "pull"], check=True)
    print("DVC data synced.")


@task
def run_dvc_repro():
    """Reproduce the entire DVC pipeline."""
    subprocess.run(["dvc", "repro"], check=True)
    print("DVC pipeline reproduced.")


@task
def build_docker_image():
    """Build the Docker image for the API."""
    subprocess.run(
        ["docker", "build", "-t", "mlops-iris-api:latest", "."],
        check=True,
    )
    print("Docker image built.")


@task
def launch_containers():
    """Start containers via docker-compose."""
    subprocess.run(["docker-compose", "up", "-d"], check=True)
    print("Containers launched.")


@flow(name="MLOps Full Pipeline")
def full_pipeline():
    """End-to-end MLOps pipeline."""
    sync_git_and_dvc()
    run_dvc_repro()
    build_docker_image()
    launch_containers()


if __name__ == "__main__":
    full_pipeline()
