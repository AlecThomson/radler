// SPDX-License-Identifier: LGPL-3.0-only

#ifndef RADLER_ALGORITHMS_MULTISCALE_STATISTICS_H_
#define RADLER_ALGORITHMS_MULTISCALE_STATISTICS_H_

#include <cstddef>
#include <map>

namespace radler::algorithms {

/// Component counts and cleaned flux grouped by scale size in pixels.
class MultiscaleStatistics {
 public:
  struct ScaleStatistics {
    std::size_t component_count = 0;
    double flux_cleaned = 0.0;
  };

  void Add(float scale, std::size_t component_count, double flux_cleaned) {
    if (component_count != 0) {
      ScaleStatistics& statistics = scales_[scale];
      statistics.component_count += component_count;
      statistics.flux_cleaned += flux_cleaned;
    }
  }

  void Merge(const MultiscaleStatistics& other) {
    for (const auto& [scale, statistics] : other.scales_) {
      Add(scale, statistics.component_count, statistics.flux_cleaned);
    }
  }

  const std::map<float, ScaleStatistics>& Scales() const { return scales_; }

 private:
  std::map<float, ScaleStatistics> scales_;
};

}  // namespace radler::algorithms

#endif  // RADLER_ALGORITHMS_MULTISCALE_STATISTICS_H_
