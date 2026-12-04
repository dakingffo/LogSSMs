"""Plot compact 3-panel OASST2 summary figure from completed run directories."""
from experiment.utils.metrics import plot_multiturn_summary


def main(argv: list[str] | None = None) -> int:
    return plot_multiturn_summary("Trees", "oasst2_summary", argv)


if __name__ == "__main__":
    raise SystemExit(main())
