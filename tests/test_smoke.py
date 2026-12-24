import paceptron


def test_package_exposes_version() -> None:
    assert isinstance(paceptron.__version__, str)
    assert paceptron.__version__
