from typer.testing import CliRunner

from autokg.cli import app


def test_cli_version_command():
    runner = CliRunner()

    result = runner.invoke(app, ["version"])

    assert result.exit_code == 0
    assert "autokg" in result.output
