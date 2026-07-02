import pytest
import sys
sys.path.insert(0, ".")


def test_preprocess_script_exists():
    import os
    assert os.path.exists("src/data/preprocess.py")


def test_train_script_exists():
    import os
    assert os.path.exists("src/models/train.py")


def test_evaluate_script_exists():
    import os
    assert os.path.exists("src/models/evaluate.py")


def test_dvc_yaml_exists():
    import os
    assert os.path.exists("dvc.yaml")


def test_dockerfile_exists():
    import os
    assert os.path.exists("Dockerfile")


def test_docker_compose_exists():
    import os
    assert os.path.exists("docker-compose.yml")


def test_requirements_exist():
    import os
    assert os.path.exists("requirements.txt")


def test_monitoring_script_exists():
    import os
    assert os.path.exists("monitoring/evidently_monitor.py")
