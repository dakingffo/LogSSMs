import os
from pathlib import Path
import shlex
import subprocess

import pytest
import torch

from experiment.utils.cpu_replay.scheduler import numerical_boundaries
from logssms.cache.args import LogStateCacheArgumentParser
from tests.core.test_logstate_batched_eviction import plan
from tests.core.test_logstate_granule_manager import fill, make_manager, new_req


@pytest.fixture(scope="module")
def reuse_model_checks(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("reuse_model")
    source = tmp_path / "reuse_model.cpp"
    source.write_text("""
#include <array>
#include <cassert>
#include <numeric>
#include <string_view>
#include "logstate/reuse_model.hpp"

using namespace logssms::logstate;

void check_estimates(double max_exponent, bool fit_exponent) {
  constexpr int g = 16, tail = 256;
  ReuseModelCore reuse(g, 8192, 1024, max_exponent, true, fit_exponent);
  LogRadixTree tree(g, g, 2, nullptr);
  tree.chain_unused_fn = [&](int cid) { return reuse.chain(cid).tail == reuse.chain(cid).origin; };
  tree.analysis_factory = [&](int origin, int64_t group) { return reuse.new_chain(origin, group); };
  const int first = reuse.new_chain(0, 42);
  const int second = reuse.new_chain(0, 42);
  std::array<int32_t, tail> prompt, other;
  std::iota(prompt.begin(), prompt.end(), 1);
  std::iota(other.begin(), other.end(), tail + 1);
  const int first_node = tree.insert(prompt.data(), prompt.data(), tail, tail, first).node_id;
  tree.insert(other.data(), prompt.data(), tail, tail, second);
  reuse.publish(first, tail);
  reuse.publish(second, tail);
  reuse.refresh(&tree);
  const auto prior = reuse.chain(first);
  assert(prior.exponent == std::min(2.0, max_exponent));
  assert(prior.tail_probability == kPriorTailAlpha / kPriorExposure);

  for (int i = 0; i < 12; ++i) {
    const auto tail_hit = tree.trace(prompt.data(), tail);
    const auto internal_hit = tree.trace(prompt.data(), tail - 4 * g);
    reuse.record_query(tree, tail_hit.node_id, tail_hit.matched_len, 42);
    reuse.record_query(tree, internal_hit.node_id, internal_hit.matched_len, 42);
  }
  reuse.refresh(&tree);
  const auto& updated = reuse.chain(first);
  const auto& unhit = reuse.chain(second);
  assert(tree.node(first_node).analysis_owner == first);
  assert(fit_exponent ? updated.exponent != prior.exponent : updated.exponent == prior.exponent);
  assert(updated.exponent == unhit.exponent);
  assert(updated.log_amplitude != prior.log_amplitude);
  assert(updated.log_amplitude > unhit.log_amplitude);
  assert(updated.tail_probability > prior.tail_probability);
  assert(unhit.tail_probability < prior.tail_probability);
}

std::array<double, 2> check_prior_estimates(ReuseModelCore& reuse, double exposure, double alpha) {
  constexpr int g = 16, tail = 2 * g;
  const auto& density = reuse.active_density(-1, tail);
  const double mass = reuse.prior_mass(2);
  assert(density.atom == alpha / exposure);
  assert(density.log_amplitude == std::log(((1.0 - alpha) / exposure) / mass));
  reuse.reset();

  LogRadixTree tree(g, g, 2, nullptr);
  tree.chain_unused_fn = [&](int cid) { return reuse.chain(cid).tail == reuse.chain(cid).origin; };
  tree.analysis_factory = [&](int origin, int64_t group) { return reuse.new_chain(origin, group); };
  const int cid = reuse.new_chain(0, 42);
  assert(reuse.chain(cid).tail_probability == alpha / exposure);
  std::array<int32_t, tail> prompt;
  std::iota(prompt.begin(), prompt.end(), 1);
  tree.insert(prompt.data(), prompt.data(), tail, tail, cid);
  reuse.publish(cid, tail);
  reuse.refresh(&tree);
  assert(reuse.chain(cid).tail_probability == alpha / exposure);
  assert(reuse.chain(cid).log_amplitude == std::log((1.0 - alpha) / (exposure * mass)));

  const auto internal = tree.trace(prompt.data(), g);
  const auto tip = tree.trace(prompt.data(), tail);
  reuse.record_query(tree, internal.node_id, internal.matched_len, 42);
  reuse.record_query(tree, tip.node_id, tip.matched_len, 42);
  reuse.refresh(&tree);
  const auto& chain = reuse.chain(cid);
  assert(chain.hit_mask == 1 && chain.exposure_mask == 1);
  assert(chain.tail_probability == (chain.tail_hits + alpha) / (chain.tail_exposure + exposure));
  const double weighted_exposure = chain.exposure[0] * reuse.bucket_avg_density(0, 2.0);
  assert(chain.log_amplitude == std::log((chain.hit_counts[0] + (1.0 - alpha)) /
                                         (weighted_exposure + exposure * mass)));
  return {chain.log_amplitude, chain.tail_probability};
}

int main(int argc, char** argv) {
  assert(argc == 2);
  if (std::string_view(argv[1]) == "fixed") {
    check_estimates(16.0, false);
    check_estimates(1.5, false);
    check_estimates(16.0, true);
  } else {
    ReuseModelCore defaults(16, 8192, 1024, 16.0, true, false);
    ReuseModelCore explicit_defaults(16, 8192, 1024, 16.0, true, false, 32.0, 0.944);
    ReuseModelCore lighter_prior(16, 8192, 1024, 16.0, true, false, 8.0, 0.944);
    ReuseModelCore lower_tail_prior(16, 8192, 1024, 16.0, true, false, 32.0, 0.5);
    auto baseline = check_prior_estimates(defaults, 32.0, 0.944);
    assert(baseline == check_prior_estimates(explicit_defaults, 32.0, 0.944));
    auto lighter = check_prior_estimates(lighter_prior, 8.0, 0.944);
    auto lower_tail = check_prior_estimates(lower_tail_prior, 32.0, 0.5);
    assert(lighter[0] > baseline[0] && lighter[1] > baseline[1]);
    assert(lower_tail[0] > baseline[0] && lower_tail[1] < baseline[1]);
  }
}
""")
    include = Path(__file__).resolve().parents[2] / "csrc" / "src"
    executable = tmp_path / "reuse_model"
    subprocess.run(
        [*shlex.split(os.environ.get("CXX", "c++")), "-std=c++20", "-I", str(include),
         str(source), "-o", str(executable)],
        check=True,
    )
    return executable


def test_fixed_exponent_still_updates_per_chain_estimates(reuse_model_checks):
    subprocess.run([str(reuse_model_checks), "fixed"], check=True)


def test_reuse_priors_affect_estimates_and_preserve_exact_defaults(reuse_model_checks):
    subprocess.run([str(reuse_model_checks), "priors"], check=True)


@pytest.mark.parametrize(("argv", "exposure", "alpha"), [
    ([], 32.0, 0.944),
    (["--prior-exposure", "8", "--prior-tail-alpha", "0.5"], 8.0, 0.5),
])
def test_reuse_prior_cache_arguments(argv, exposure, alpha):
    parser = LogStateCacheArgumentParser()
    config = parser.make_config(vars(parser.parser.parse_args(argv)))
    assert config.prior_exposure == exposure
    assert config.prior_tail_alpha == alpha


@pytest.mark.parametrize("same_reclaim", [True, False])
def test_reclaim_counts_an_evicted_leaf_once_after_multiple_materializations(same_reclaim):
    manager = make_manager(frames=192)

    def evict_leaf(target):
        eviction = plan(manager, target - manager._allocator.free_frames)
        assert eviction["ok"]
        assert not len(eviction["mat_cmds"])
        manager._execute_eviction_gpu_cmds(eviction)
        assert manager.eviction_stats()["leaf_evictions"] == 1

    with numerical_boundaries():
        fill(manager, new_req(manager, torch.arange(192)))
        target = manager._allocator.free_frames + 18
        with manager._reclaim():
            for count in range(1, 4):
                eviction = plan(manager, target - manager._allocator.free_frames)
                assert eviction["ok"] and len(eviction["mat_cmds"]) == 1
                assert manager.eviction_stats()["leaf_evictions"] == 0
                assert manager.eviction_stats()["materializations"] == count - 1
                manager._execute_eviction_gpu_cmds(eviction)
            if same_reclaim:
                evict_leaf(target)
        if not same_reclaim:
            with manager._reclaim():
                evict_leaf(target)
    manager.check_integrity()
    stats = manager.eviction_stats()
    assert stats["reclaim_calls"] == (1 if same_reclaim else 2)
    assert stats["materializations"] == 3
    assert stats["materialized_then_evicted_same_reclaim"] == int(same_reclaim)
