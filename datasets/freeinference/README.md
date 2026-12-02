# FreeInference Agentic Trace (`2026-09-01.jsonl.zst`)

Multi-harness human-driven agentic serving trace from **Harvard MadSys & UChicago**:
[`harvardMadsys/freeinference_agentic_trace`](https://huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace) (`release/2026-08-30_2026-09-05/traces/2026-09-01.jsonl.zst`, 9.9 MB compressed, CC-BY-4.0).

## Overview

- **Source**: `harvardMadsys/freeinference_agentic_trace` (`2026-09-01.jsonl.zst`, 275 top-level sessions)
- **Paper**: *From Requests to Sessions: A Large-Scale Characterization of Human-Driven Agentic Workloads* (Nixon et al., 2026, Zenodo DOI: `10.5281/zenodo.23903440`)
- **Harnesses**: All agent harnesses preserved (led by `hermes` general assistant/tool agent ~50%, plus `pi`, `codex`, `oh-my-pi`, `opencode`, `kilo`, `copilot`, `claude-code`, etc.)
- **Block Granularity**: Exact **16-token chained blocks** (`o200k_base` tiktoken `block_ids`), with nested subagent sessions, input mutations, and exact gateway timestamps (`start_ms` / `end_ms`).

## Citation

```bibtex
@misc{nixon2026requests,
  title  = {From Requests to Sessions: A Large-Scale Characterization of Human-Driven Agentic Workloads},
  author = {Nixon, William and Tian, Muxin and Zheng, Yunjia and Gunawi, Haryadi S. and Yang, Juncheng},
  year   = {2026},
  month  = nov,
  doi    = {10.5281/zenodo.23903440},
  url    = {https://doi.org/10.5281/zenodo.23903440}
}
```
