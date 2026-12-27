#include "verified_softmax.hpp"

#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

template <typename T>
void print_softmax_json(
    const std::string& mode,
    const verified_softmax::OnlineSoftmaxState<T>& st,
    const std::vector<T>& out,
    int prec) {
  std::cout << std::setprecision(prec)
            << "{\"mode\":\"" << mode << "\","
            << "\"m\":" << st.m << ","
            << "\"d\":" << st.d << ","
            << "\"probs\":[";
  for (std::size_t i = 0; i < out.size(); ++i) {
    if (i > 0) std::cout << ",";
    std::cout << out[i];
  }
  std::cout << "]}\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::string mode = "online64";
  std::size_t tile_size = 4;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--mode" && i + 1 < argc) {
      mode = argv[++i];
    } else if (arg == "--tile-size" && i + 1 < argc) {
      tile_size = static_cast<std::size_t>(std::strtoull(argv[++i], nullptr, 10));
    } else if (arg == "--help" || arg == "-h") {
      std::cout << "Usage: softmax_cli --mode <safe64|safe32|online64|online32|tiled64|attention64|attention32> [--tile-size K]\n"
                << "Reads whitespace-separated numbers from stdin.\n"
                << "For attention modes, reads n followed by n scores and n values.\n";
      return 0;
    }
  }

  if (mode == "attention64" || mode == "attention32") {
    std::size_t n = 0;
    if (!(std::cin >> n)) {
      std::cerr << "Failed to read vector length n\n";
      return 2;
    }
    if (mode == "attention64") {
      std::vector<double> scores(n), values(n);
      for (std::size_t i = 0; i < n; ++i) std::cin >> scores[i];
      for (std::size_t i = 0; i < n; ++i) std::cin >> values[i];
      const auto st = verified_softmax::tiled_online_attention_1d_state<double>(
          scores.data(), values.data(), n, tile_size);
      const double ref = verified_softmax::two_pass_attention_1d<double>(
          scores.data(), values.data(), n);
      std::cout << std::setprecision(17)
                << "{\"mode\":\"attention64\",\"tile_size\":" << tile_size
                << ",\"m\":" << st.m << ",\"d\":" << st.d << ",\"o\":" << st.o
                << ",\"output\":" << st.output() << ",\"two_pass_output\":" << ref << "}\n";
    } else {
      std::vector<float> scores(n), values(n);
      for (std::size_t i = 0; i < n; ++i) std::cin >> scores[i];
      for (std::size_t i = 0; i < n; ++i) std::cin >> values[i];
      const auto st = verified_softmax::tiled_online_attention_1d_state<float>(
          scores.data(), values.data(), n, tile_size);
      const float ref = verified_softmax::two_pass_attention_1d<float>(
          scores.data(), values.data(), n);
      std::cout << std::setprecision(9)
                << "{\"mode\":\"attention32\",\"tile_size\":" << tile_size
                << ",\"m\":" << st.m << ",\"d\":" << st.d << ",\"o\":" << st.o
                << ",\"output\":" << st.output() << ",\"two_pass_output\":" << ref << "}\n";
    }
    return 0;
  }

  std::vector<double> raw;
  double v = 0.0;
  while (std::cin >> v) {
    raw.push_back(v);
  }
  if (raw.empty()) {
    std::cerr << "Input vector must be nonempty\n";
    return 2;
  }

  if (mode == "safe64") {
    std::vector<double> out(raw.size());
    const auto st = verified_softmax::safe_softmax_fp64(raw.data(), out.data(), raw.size());
    print_softmax_json(mode, st, out, 17);
  } else if (mode == "online64") {
    std::vector<double> out(raw.size());
    const auto st = verified_softmax::online_softmax<double>(raw.data(), out.data(), raw.size());
    print_softmax_json(mode, st, out, 17);
  } else if (mode == "tiled64") {
    const auto st = verified_softmax::tiled_softmax_reduce<double>(raw.data(), raw.size(), tile_size);
    std::vector<double> out(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) {
      out[i] = std::exp(raw[i] - st.m) / st.d;
    }
    print_softmax_json(mode, st, out, 17);
  } else if (mode == "safe32" || mode == "online32") {
    std::vector<float> xf(raw.size()), out(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) xf[i] = static_cast<float>(raw[i]);
    const auto st = (mode == "safe32")
                        ? verified_softmax::safe_softmax_fp32(xf.data(), out.data(), xf.size())
                        : verified_softmax::online_softmax<float>(xf.data(), out.data(), xf.size());
    print_softmax_json(mode, st, out, 9);
  } else {
    std::cerr << "Unknown mode: " << mode << "\n";
    return 2;
  }
  return 0;
}
