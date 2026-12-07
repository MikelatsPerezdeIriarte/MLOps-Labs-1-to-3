"""Command Line Interface for the image tool."""

from pathlib import Path

import click
from PIL import Image

from mylib.image_ops import predict_class, resize_image, to_grayscale


@click.group()
def cli() -> None:
    """Image classification and preprocessing CLI."""


@cli.command()
@click.argument(
    "image_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
def predict(image_path: Path) -> None:
    """Predict the class of an image."""
    with Image.open(image_path) as image:
        result = predict_class(image.convert("RGB"))
    click.echo(result)


@cli.command()
@click.argument(
    "image_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.argument("width", type=int)
@click.argument("height", type=int)
@click.option(
    "--output",
    "-o",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
)
def resize(image_path: Path, width: int, height: int, output: Path | None) -> None:
    """Resize an image and save it as PNG."""
    with Image.open(image_path) as image:
        try:
            result = resize_image(image.convert("RGB"), width, height)
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc

    if output is None:
        output = image_path.with_name(f"{image_path.stem}_{width}x{height}.png")

    result.save(output)
    click.echo(f"Saved resized image to {output}")


@cli.command()
@click.argument(
    "image_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option(
    "--output",
    "-o",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
)
def preprocess(image_path: Path, output: Path | None) -> None:
    """Convert an image to grayscale."""
    with Image.open(image_path) as image:
        result = to_grayscale(image.convert("RGB"))

    if output is None:
        output = image_path.with_name(f"{image_path.stem}_gray.png")

    result.save(output)
    click.echo(f"Saved preprocessed image to {output}")


if __name__ == "__main__":
    cli()
