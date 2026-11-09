// SPDX-License-Identifier: LGPL-3.0-only

#include "math/rms_image.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <vector>

#include <aocommon/image.h>
#include <aocommon/units/fluxdensity.h>

#include <schaapcommon/math/restoreimage.h>
#include <schaapcommon/threading/staticfor.h>
#include <schaapcommon/threading/threadpool.h>

using aocommon::Image;

namespace radler::math::rms_image {

namespace {
// The lowest value of image[start, end) that is lower than first, or first.
// NaNs are skipped, because a comparison with a NaN is false. The values are
// compared in eight independent lanes, so that the compiler can vectorise the
// loop without changing the result.
float ChunkMin(const Image& image, size_t start, size_t end, float first) {
  constexpr size_t kLanes = 8;
  std::array<float, kLanes> lanes;
  lanes.fill(first);
  size_t i = start;
  for (; i + kLanes <= end; i += kLanes) {
    for (size_t lane = 0; lane != kLanes; ++lane) {
      // With std::min, GCC does not vectorise the loop.
      lanes[lane] =
          image[i + lane] < lanes[lane] ? image[i + lane] : lanes[lane];
    }
  }
  float minimum = *std::min_element(lanes.begin(), lanes.end());
  for (; i != end; ++i) {
    minimum = std::min(minimum, image[i]);
  }
  return minimum;
}

// The same as image.Min(), i.e. *std::min_element(), in parallel: when the
// first value is NaN, the result is NaN; otherwise it is the lowest value of
// the values that are not NaN.
float ParallelMin(const Image& image) {
  assert(!image.Empty());
  const float first = image[0];
  if (std::isnan(first)) return first;
  // Every chunk starts from the first value, so that NaNs in a chunk are
  // skipped in the same way as std::min_element() does.
  std::vector<float> minima(schaapcommon::ThreadPool::GetInstance().NThreads(),
                            first);
  schaapcommon::StaticFor<size_t> loop;
  loop.Run(0, image.Size(), [&](size_t start, size_t end, size_t chunk) {
    minima[chunk] = ChunkMin(image, start, end, first);
  });
  return *std::min_element(minima.begin(), minima.end());
}
}  // namespace

void Make(Image& rms_output, const Image& input_image, double window_size,
          long double beam_major, long double beam_minor, long double beam_pa,
          long double pixel_scale_l, long double pixel_scale_m) {
  // rms_output is reallocated before input_image has been read completely.
  assert(&rms_output != &input_image);
  Image image(input_image.Width(), input_image.Height());
  rms_output = Image(input_image.Width(), input_image.Height());
  schaapcommon::StaticFor<size_t> loop;
  loop.Run(0, image.Size(), [&](size_t start, size_t end) {
    for (size_t i = start; i != end; ++i) {
      image[i] = input_image[i] * input_image[i];
      rms_output[i] = 0.0;
    }
  });

  schaapcommon::math::RestoreImage(
      rms_output.Data(), image.Data(), image.Width(), image.Height(),
      beam_major * window_size, beam_minor * window_size, beam_pa,
      pixel_scale_l, pixel_scale_m);

  const double s = std::sqrt(2.0 * M_PI);
  const long double sigmaMaj = beam_major / (2.0L * sqrtl(2.0L * logl(2.0L)));
  const long double sigmaMin = beam_minor / (2.0L * sqrtl(2.0L * logl(2.0L)));
  const double norm = 1.0 / (s * sigmaMaj / pixel_scale_l * window_size * s *
                             sigmaMin / pixel_scale_l * window_size);
  loop.Run(0, rms_output.Size(), [&](size_t start, size_t end) {
    for (size_t i = start; i != end; ++i) {
      rms_output[i] = std::sqrt(rms_output[i] * norm);
    }
  });
}

void SlidingMinimum(Image& output, const Image& input, size_t window_size) {
  const size_t width = input.Width();
  output = Image(width, input.Height());
  Image temp(output);

  schaapcommon::StaticFor<size_t> loop;

  loop.Run(0, input.Height(), [&](size_t yStart, size_t yEnd) {
    for (size_t y = yStart; y != yEnd; ++y) {
      float* outRowptr = &temp[y * width];
      const float* inRowptr = &input[y * width];
      for (size_t x = 0; x != width; ++x) {
        size_t left = std::max(x, window_size / 2) - window_size / 2;
        size_t right = std::min(x, width - window_size / 2) + window_size / 2;
        outRowptr[x] = *std::min_element(inRowptr + left, inRowptr + right);
      }
    }
  });

  loop.Run(0, width, [&](size_t xStart, size_t xEnd) {
    aocommon::UVector<float> vals;
    for (size_t x = xStart; x != xEnd; ++x) {
      for (size_t y = 0; y != input.Height(); ++y) {
        size_t top = std::max(y, window_size / 2) - window_size / 2;
        size_t bottom =
            std::min(y, input.Height() - window_size / 2) + window_size / 2;
        vals.clear();
        for (size_t winY = top; winY != bottom; ++winY) {
          vals.push_back(temp[winY * width + x]);
        }
        output[y * width + x] = *std::min_element(vals.begin(), vals.end());
      }
    }
  });
}

void SlidingMaximum(Image& output, const Image& input, size_t window_size) {
  Image flipped(input);
  flipped.Negate();
  SlidingMinimum(output, flipped, window_size);
  output.Negate();
}

void MakeWithNegativityLimit(Image& rms_output, const Image& input_image,
                             double window_size, long double beam_major,
                             long double beam_minor, long double beam_pa,
                             long double pixel_scale_l,
                             long double pixel_scale_m) {
  Make(rms_output, input_image, window_size, beam_major, beam_minor, beam_pa,
       pixel_scale_l, pixel_scale_m);
  Image sliding_minimum(input_image.Width(), input_image.Height());
  double beam_in_pixels = std::max(beam_major / pixel_scale_l, 1.0L);
  SlidingMinimum(sliding_minimum, input_image, window_size * beam_in_pixels);
  schaapcommon::StaticFor<size_t> loop;
  loop.Run(0, rms_output.Size(), [&](size_t start, size_t end) {
    for (size_t i = start; i != end; ++i) {
      rms_output[i] = std::max<float>(
          rms_output[i], std::abs(sliding_minimum[i]) * (1.5 / 5.0));
    }
  });
}

double MakeRmsFactorImage(Image& rms_image, double local_rms_strength,
                          aocommon::LogReceiver& log_receiver) {
  const double stddev = ParallelMin(rms_image);
  log_receiver.Info << "Lowest RMS in image: "
                    << aocommon::units::FluxDensity::ToNiceString(stddev)
                    << '\n';
  if (stddev < 0.0) {
    throw std::runtime_error(
        "RMS image can only contain values >= 0, but contains values < "
        "0.0");
  }
  // Convert the RMS image to a "factor" that can be multiplied with the
  // image. The factor will be 1 at the minimum RMS such that Jy remains
  // somewhat interpretable.
  schaapcommon::StaticFor<size_t> loop;
  if (local_rms_strength == 1.0) {
    // Optimization of generic case to avoid unnecessary std::pow evaluation.
    loop.Run(0, rms_image.Size(), [&](size_t start, size_t end) {
      for (size_t i = start; i != end; ++i) {
        if (rms_image[i] != 0.0) rms_image[i] = stddev / rms_image[i];
      }
    });
  } else if (local_rms_strength == 0.0) {
    // This special case is needed to make sure that zeros in the image are
    // still converted to one.
    rms_image = 1.0;
  } else {
    loop.Run(0, rms_image.Size(), [&](size_t start, size_t end) {
      for (size_t i = start; i != end; ++i) {
        if (rms_image[i] != 0.0) {
          rms_image[i] = std::pow(stddev / rms_image[i], local_rms_strength);
        }
      }
    });
  }
  return stddev;
}

}  // namespace radler::math::rms_image
