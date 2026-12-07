"""Tests for the CLI."""

from pathlib import Path

from click.testing import CliRunner
from PIL import Image

from cli.cli import cli
from mylib.image_ops import CLASS_NAMES


def _make_image(path: Path) -> None:
    Image.new("RGB", (20, 10), "green").save(path)


def test_predict_cli(tmp_path: Path) -> None:
    image_path = tmp_path / "input.png"
    _make_image(image_path)

    runner = CliRunner()
    result = runner.invoke(cli, ["predict", str(image_path)])

    assert result.exit_code == 0
    assert result.output.strip() in CLASS_NAMES


def test_resize_cli(tmp_path: Path) -> None:
    image_path = tmp_path / "input.png"
    output_path = tmp_path / "output.png"
    _make_image(image_path)

    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["resize", str(image_path), "32", "24", "-o", str(output_path)],
    )

    assert result.exit_code == 0
    with Image.open(output_path) as image:
        assert image.size == (32, 24)


def test_preprocess_cli(tmp_path: Path) -> None:
    image_path = tmp_path / "input.png"
    output_path = tmp_path / "gray.png"
    _make_image(image_path)

    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["preprocess", str(image_path), "-o", str(output_path)],
    )

    assert result.exit_code == 0
    with Image.open(output_path) as image:
        assert image.mode == "L"
