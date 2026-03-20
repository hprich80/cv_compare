"""Console script for cv_compare."""

import typer
from rich.console import Console

from cv_compare import utils

app = typer.Typer()
console = Console()


@app.command()
def main() -> None:
    """Console script for cv_compare."""
    console.print("Replace this message by putting your code into cv_compare.cli.main")
    console.print("See Typer documentation at https://typer.tiangolo.com/")
    utils.do_something_useful()


if __name__ == "__main__":
    app()
