from experiment.utils.metrics import _window_output_counts


def test_window_output_counts_exclude_cold_requests_and_ignore_tpot():
    records = [
        # Submitted before the window, even though its first token arrives inside.
        {"tics": [0.99, 1.01, 1.03, 1.04, 1.05]},
        # Slow generation still qualifies. The token after the cutoff is excluded.
        {"tics": [1.0, 1.125, 1.5, 1.75, 1.8, 1.9]},
        # Only the less restrictive TTFT target admits this request.
        {"tics": [1.0, 1.25, 1.26, 1.27]},
        {"tics": [1.0, 1.01, 1.02]},
    ]

    assert _window_output_counts(records, 1.0, 1.5, (125, 250)) == (3, [2, 3])


def test_window_output_counts_include_late_first_tokens_only_in_total():
    records = [
        {"tics": [submitted, 1.35, 1.37, 1.38, 1.40]}
        for submitted in (0.99, 1.00, 1.01)
    ]

    assert _window_output_counts(records, 1.0, 1.5, (250,)) == (4, [0])
