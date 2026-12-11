from experiment.ablation_online_analysis.run_online_analysis import describe_history


def test_backtrack_depth_uses_completed_descendants_of_the_shared_prefix():
    def request(uid, parent, t, prompt, output, *, duration=1, session="session"):
        return {
            "uid": uid,
            "parent": parent,
            "tree_id": session,
            "t": t,
            "api_time": duration,
            "prompt_token_ids": prompt,
            "generated_token_ids": output,
            "output_cap": len(output),
        }

    requests = [
        request("parent", None, 0, [1, 2], [3]),
        request("unrelated", None, 1, [1, 9], list(range(10, 30))),
        request("prior_branch", "parent", 2, [1, 2, 3, 4], [5, 6, 7, 8]),
        request("other_session", None, 3, [1, 2, 3], list(range(10, 30)), session="other"),
        request("in_flight", None, 4, [1, 2, 3], list(range(10, 30)), duration=4),
        request("return", "parent", 6, [1, 2, 3, 20], [21]),
        request("tip", "prior_branch", 6, [1, 2, 3, 4, 5, 6, 7, 8, 20], [21]),
        request("later", None, 8, [1, 2, 3], list(range(10, 30))),
    ]

    records, depths = describe_history(requests)

    assert records["return"] == (3, 1, True)
    assert depths == {"prior_branch": 0, "return": 5, "tip": 0}
