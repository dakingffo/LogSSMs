from experiment.utils.metrics import _window_output_counts


def test_window_output_counts_use_full_request_latency():
    records = [
        # A cold-start request with high TTFT straddles both window boundaries.
        {"tics": [0.6, 0.98, 1.0, 1.04, 1.08, 1.12, 1.13, 1.14]},
        # The slow final token outside the window makes this request miss TPOT.
        {"tics": [1.0, 1.06, 1.09, 1.30, 1.31, 1.32]},
        # Cold-start requests still need to meet the TPOT target.
        {"tics": [0.6, 0.85, 1.03, 1.07, 1.09, 1.095]},
        {"tics": [1.0, 1.10, 1.11, 1.12]},
        {"tics": [1.0, 1.01, 1.02]},
    ]

    assert _window_output_counts(records, 1.0, 1.1, ((250, 50), (500, 150))) == (8, [4, 8])


def test_window_output_counts_enforce_ttft_starting_at_the_window_boundary():
    records = [
        {"tics": [submitted, 1.35, 1.37, 1.38, 1.40]}
        for submitted in (0.99, 1.00, 1.01)
    ]

    assert _window_output_counts(records, 1.0, 1.5, ((250, 50),)) == (6, [2])
