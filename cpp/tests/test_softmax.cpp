#include "verified_softmax.hpp"

#include <cmath>
#include <cstddef>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char* name) {
  if (cond) {
    ++g_passed;
  } else {
    ++g_failed;
    std::cerr << "[FAIL] " << name << "\n";
  }
}

template <typename T>
bool approx_eq(T a, T b, T tol) {
  return std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= tol;
}

void test_extreme_magnitudes_fp64() {
  // Naive exp(1000.0) overflows IEEE-754 double (max ~1.79e308, exp(709.78) overflows).
  const std::vector<double> x = {1000.0, 1001.0, 999.0, 1000.5, -1000.0};
  std::vector<double> safe_out(x.size()), online_out(x.size());

  const auto st_safe = verified_softmax::safe_softmax_fp64(x.data(), safe_out.data(), x.size());
  const auto st_online = verified_softmax::online_softmax<double>(x.data(), online_out.data(), x.size());

  check(std::isinf(std::exp(x[0])), "naive_exp_overflows_fp64");
  check(st_safe.m == 1001.0 && st_online.m == 1001.0, "extreme_fp64_max_exact");
  check(st_safe.d >= 1.0 && st_safe.d <= static_cast<double>(x.size()), "extreme_fp64_normalizer_bounds");
  check(approx_eq(st_safe.d, st_online.d, 1e-12), "extreme_fp64_safe_vs_online_d");

  double sum_safe = 0.0, sum_online = 0.0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    check(std::isfinite(safe_out[i]) && safe_out[i] >= 0.0 && safe_out[i] <= 1.0, "extreme_fp64_safe_finite_range");
    check(std::isfinite(online_out[i]) && online_out[i] >= 0.0 && online_out[i] <= 1.0, "extreme_fp64_online_finite_range");
    check(approx_eq(safe_out[i], online_out[i], 1e-14), "extreme_fp64_prob_match");
    sum_safe += safe_out[i];
    sum_online += online_out[i];
  }
  check(approx_eq(sum_safe, 1.0, 1e-14), "extreme_fp64_sum_one_safe");
  check(approx_eq(sum_online, 1.0, 1e-14), "extreme_fp64_sum_one_online");

  // Negative extreme: naive exp(-1000.0) underflows to 0 -> 0/0 = NaN.
  const std::vector<double> neg = {-1000.0, -999.0, -1001.0};
  std::vector<double> neg_out(neg.size());
  const auto st_neg = verified_softmax::online_softmax<double>(neg.data(), neg_out.data(), neg.size());
  const double neg_sum = std::accumulate(neg_out.begin(), neg_out.end(), 0.0);
  check(std::exp(neg[0]) == 0.0, "naive_exp_underflows_fp64");
  check(st_neg.m == -999.0 && approx_eq(neg_sum, 1.0, 1e-14), "extreme_neg_fp64_exact");
}

void test_extreme_magnitudes_fp32() {
  // Naive expf(90.0f) overflows IEEE-754 float (expf(88.72f) overflows).
  const std::vector<float> x = {90.0f, 91.5f, 89.0f, 90.25f};
  std::vector<float> safe_out(x.size()), online_out(x.size());

  const auto st_safe = verified_softmax::safe_softmax_fp32(x.data(), safe_out.data(), x.size());
  const auto st_online = verified_softmax::online_softmax<float>(x.data(), online_out.data(), x.size());

  check(std::isinf(std::exp(x[0])), "naive_exp_overflows_fp32");
  check(st_safe.m == 91.5f && st_online.m == 91.5f, "extreme_fp32_max_exact");
  check(st_safe.d >= 1.0f && st_safe.d <= static_cast<float>(x.size()), "extreme_fp32_normalizer_bounds");

  float sum = 0.0f;
  for (std::size_t i = 0; i < x.size(); ++i) {
    check(approx_eq(safe_out[i], online_out[i], 1e-6f), "extreme_fp32_prob_match");
    sum += online_out[i];
  }
  check(approx_eq(sum, 1.0f, 1e-6f), "extreme_fp32_sum_one");
}

void test_shift_invariance() {
  const std::vector<double> base = {-3.5, 0.25, 4.75, -1.0, 2.0, 4.75};
  std::vector<double> ref(base.size());
  verified_softmax::safe_softmax_fp64(base.data(), ref.data(), base.size());

  const std::vector<double> shifts = {-1000.0, -42.5, 0.0, 42.5, 1000.0};
  for (double c : shifts) {
    std::vector<double> shifted(base.size()), out(base.size());
    for (std::size_t i = 0; i < base.size(); ++i) shifted[i] = base[i] + c;
    verified_softmax::online_softmax<double>(shifted.data(), out.data(), shifted.size());
    for (std::size_t i = 0; i < base.size(); ++i) {
      check(approx_eq(out[i], ref[i], 1e-13), "shift_invariance_fp64");
    }
  }
}

void test_monotonicity_and_uniform() {
  const std::vector<double> x = {-5.0, -1.2, 0.0, 0.0, 2.3, 6.1};
  std::vector<double> p(x.size());
  verified_softmax::online_softmax<double>(x.data(), p.data(), x.size());
  for (std::size_t i = 0; i + 1 < x.size(); ++i) {
    if (x[i] < x[i + 1]) {
      check(p[i] < p[i + 1], "strict_monotonicity");
    } else if (x[i] == x[i + 1]) {
      check(approx_eq(p[i], p[i + 1], 1e-15), "tie_equality");
    }
  }

  const std::vector<double> unif(8, 123.456);
  std::vector<double> pu(unif.size());
  const auto st = verified_softmax::online_softmax<double>(unif.data(), pu.data(), unif.size());
  check(approx_eq(st.d, 8.0, 1e-14), "uniform_normalizer_equals_n");
  for (double v : pu) {
    check(approx_eq(v, 0.125, 1e-15), "uniform_prob_equals_1_over_n");
  }
}

void test_tiled_associativity_and_attention() {
  std::mt19937_64 rng(20261227ULL);
  std::uniform_real_distribution<double> score_dist(-20.0, 20.0);
  std::uniform_real_distribution<double> val_dist(-5.0, 5.0);

  const std::size_t n = 67;
  std::vector<double> scores(n), values(n);
  for (std::size_t i = 0; i < n; ++i) {
    scores[i] = score_dist(rng) + 750.0;  // shifted into naive-overflow regime
    values[i] = val_dist(rng);
  }

  const auto ref_sm = verified_softmax::online_softmax_reduce<double>(scores.data(), n);
  const double ref_att = verified_softmax::two_pass_attention_1d<double>(scores.data(), values.data(), n);

  const std::vector<std::size_t> tile_sizes = {1, 2, 3, 4, 7, 16, 32, 67, 128};
  for (std::size_t ts : tile_sizes) {
    const auto tiled_sm = verified_softmax::tiled_softmax_reduce<double>(scores.data(), n, ts);
    check(tiled_sm.m == ref_sm.m, "tiled_softmax_max_match");
    check(approx_eq(tiled_sm.d, ref_sm.d, 1e-12), "tiled_softmax_d_match");

    const double tiled_att = verified_softmax::tiled_online_attention_1d<double>(
        scores.data(), values.data(), n, ts);
    check(approx_eq(tiled_att, ref_att, 1e-12), "tiled_attention_matches_two_pass");
  }

  // Direct 3-way merge associativity: merge(merge(A, B), C) == merge(A, merge(B, C))
  const auto A = verified_softmax::tiled_online_attention_1d_state<double>(scores.data(), values.data(), 19, 5);
  const auto B = verified_softmax::tiled_online_attention_1d_state<double>(scores.data() + 19, values.data() + 19, 23, 7);
  const auto C = verified_softmax::tiled_online_attention_1d_state<double>(scores.data() + 42, values.data() + 42, n - 42, 4);

  const auto left = verified_softmax::OnlineAttentionState<double>::merge(
      verified_softmax::OnlineAttentionState<double>::merge(A, B), C);
  const auto right = verified_softmax::OnlineAttentionState<double>::merge(
      A, verified_softmax::OnlineAttentionState<double>::merge(B, C));

  check(left.m == right.m, "merge_assoc_m");
  check(approx_eq(left.d, right.d, 1e-12), "merge_assoc_d");
  check(approx_eq(left.o, right.o, 1e-12), "merge_assoc_o");
  check(approx_eq(left.output(), right.output(), 1e-13), "merge_assoc_output");
}

}  // namespace

int main() {
  test_extreme_magnitudes_fp64();
  test_extreme_magnitudes_fp32();
  test_shift_invariance();
  test_monotonicity_and_uniform();
  test_tiled_associativity_and_attention();

  std::cout << "C++17 Verified Softmax Kernel Tests: " << g_passed << " passed, "
            << g_failed << " failed.\n";
  return (g_failed == 0) ? 0 : 1;
}
