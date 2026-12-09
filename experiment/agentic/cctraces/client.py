"""Benchmark live CC-traces sessions using exact parent token IDs."""
from pathlib import Path

from experiment.utils import agentic_client


def parse_args(argv: list[str] | None = None):
    return agentic_client.parse_args(
        argv, dataset="cc-traces-weka-062126", out_dir=Path(__file__).resolve().parent / "results",
        description=__doc__,
    )


def main(argv: list[str] | None = None) -> int:
    return agentic_client.run_cli(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
