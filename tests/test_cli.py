from typer.testing import CliRunner

from flywheel import __version__
from flywheel.cli import app

runner = CliRunner()


def test_version():
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.stdout


def test_run_requires_config():
    result = runner.invoke(app, ["run"])
    assert result.exit_code != 0
