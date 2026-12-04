"""Plot compact 3-panel ShareGPT summary figure from completed run directories."""
from experiment.utils.metrics import plot_multiturn_summary


def main(argv: list[str] | None = None) -> int:
    return plot_multiturn_summary("Sessions", "sharegpt_summary", argv)


if __name__ == "__main__":
    raise SystemExit(main())
