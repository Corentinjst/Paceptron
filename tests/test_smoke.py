from importlib.metadata import version


def test_package_is_installed_with_a_version() -> None:
    import paceptron  # noqa: F401  # the package must be importable

    assert version("paceptron")
