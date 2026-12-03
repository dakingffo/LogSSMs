"""Plot FreeInference throughput, TTFT, and appendix figures from run directories."""
from experiment.utils.metrics import plot_sweep


def main(argv: list[str] | None = None) -> int:
    return plot_sweep("Sessions", argv)


if __name__ == "__main__":
    raise SystemExit(main())
