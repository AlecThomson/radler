
// SPDX-License-Identifier: LGPL-3.0-only

#include <cmath>
#include <limits>

#include <boost/test/unit_test.hpp>

#include <aocommon/logger.h>

#include <schaapcommon/threading/threadpool.h>

#include "math/rms_image.h"

namespace radler::math {

BOOST_AUTO_TEST_SUITE(rms_image)

BOOST_AUTO_TEST_CASE(make_rms_factor_image) {
  aocommon::LogReceiver log_receiver;
  aocommon::Logger::SetVerbosity(aocommon::LogVerbosityLevel::kQuiet);
  const aocommon::Image input(1, 3, {4.0, 16.0, 9.0});

  aocommon::Image test_data(input);
  MakeRmsFactorImage(test_data, 0.0, log_receiver);
  BOOST_CHECK_CLOSE_FRACTION(test_data[0], 1.0, 1e-6);
  BOOST_CHECK_CLOSE_FRACTION(test_data[1], 1.0, 1e-6);
  BOOST_CHECK_CLOSE_FRACTION(test_data[2], 1.0, 1e-6);

  test_data = input;
  MakeRmsFactorImage(test_data, 1.0, log_receiver);
  BOOST_CHECK_CLOSE_FRACTION(test_data[0], 1.0, 1e-6);
  BOOST_CHECK_CLOSE_FRACTION(test_data[1], 0.25, 1e-6);
  BOOST_CHECK_CLOSE_FRACTION(test_data[2], 4.0 / 9.0, 1e-6);

  test_data = input;
  MakeRmsFactorImage(test_data, 0.5, log_receiver);
  BOOST_CHECK_CLOSE_FRACTION(test_data[0], 1.0, 1e-6);
  BOOST_CHECK_CLOSE_FRACTION(test_data[1], 0.5, 1e-6);
  BOOST_CHECK_CLOSE_FRACTION(test_data[2], 2.0 / 3.0, 1e-6);

  // Special case: data contains a zero.
  test_data = aocommon::Image(1, 3, {0.0, 1.0, 16.0});
  MakeRmsFactorImage(test_data, 0.0, log_receiver);
  BOOST_CHECK_CLOSE_FRACTION(test_data[0], 1.0, 1e-6);
  BOOST_CHECK_CLOSE_FRACTION(test_data[1], 1.0, 1e-6);
  BOOST_CHECK_CLOSE_FRACTION(test_data[2], 1.0, 1e-6);

  // Even more special: data contains a zero while RMS correction is still
  // requested. A zero local mean implies that there is a large part of the
  // image without any noise in it: this suggests something went really
  // wrong. Because there is no way to normalize such an image, zeros
  // are returned, which in turn will cause no deconvolution to occur.
  test_data = aocommon::Image(1, 3, {0.0, 1.0, 16.0});
  MakeRmsFactorImage(test_data, 1.0, log_receiver);
  BOOST_CHECK_CLOSE_FRACTION(test_data[0], 0.0, 1e-6);
  BOOST_CHECK_CLOSE_FRACTION(test_data[1], 0.0, 1e-6);
  BOOST_CHECK_CLOSE_FRACTION(test_data[2], 0.0, 1e-6);
}

namespace {
// Makes sure that the parallel loops are actually split into several chunks.
class MultiThreadedFixture {
 public:
  MultiThreadedFixture() {
    schaapcommon::ThreadPool::GetInstance().SetNThreads(4);
  }
  ~MultiThreadedFixture() {
    schaapcommon::ThreadPool::GetInstance().SetNThreads(1);
  }
};
}  // namespace

BOOST_FIXTURE_TEST_CASE(make_constant_image, MultiThreadedFixture) {
  constexpr size_t kSize = 256;
  constexpr double kPixelScale = 1.0;
  constexpr double kBeamSize = 3.0;
  constexpr double kWindowSize = 5.0;
  const aocommon::Image input(kSize, kSize, -3.0f);
  aocommon::Image rms;
  Make(rms, input, kWindowSize, kBeamSize, kBeamSize, 0.0, kPixelScale,
       kPixelScale);
  BOOST_REQUIRE_EQUAL(rms.Width(), kSize);
  BOOST_REQUIRE_EQUAL(rms.Height(), kSize);
  // Far enough from the border, the RMS of a constant image is the absolute
  // value of that constant. Rows from every chunk of the parallel loops are
  // checked.
  for (size_t y = kSize / 4; y != kSize * 3 / 4; ++y) {
    for (size_t x = kSize / 4; x != kSize * 3 / 4; ++x) {
      BOOST_CHECK_CLOSE_FRACTION(rms[y * kSize + x], 3.0, 1.0e-3);
    }
  }
}

BOOST_FIXTURE_TEST_CASE(make_rms_factor_image_parallel, MultiThreadedFixture) {
  aocommon::LogReceiver log_receiver;
  aocommon::Logger::SetVerbosity(aocommon::LogVerbosityLevel::kQuiet);
  // With multiple threads, the NaN ends up in the first chunk and the lowest
  // value in the last. NaNs are skipped, except when the first value is a NaN.
  constexpr size_t kSize = 100;
  constexpr size_t kNanIndex = 10;
  constexpr size_t kLowestIndex = kSize * kSize - 10;
  constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
  // Strength 1 uses a division, other strengths std::pow().
  for (const double strength : {1.0, 0.8}) {
    aocommon::Image image(kSize, kSize, 2.0f);
    image[kNanIndex] = kNan;
    image[kLowestIndex] = 1.0f;
    BOOST_CHECK_EQUAL(MakeRmsFactorImage(image, strength, log_receiver), 1.0);
    const float expected = std::pow(0.5, strength);
    for (size_t i = 0; i != image.Size(); ++i) {
      if (i == kNanIndex) {
        BOOST_CHECK(std::isnan(image[i]));
      } else if (i == kLowestIndex) {
        BOOST_CHECK_CLOSE_FRACTION(image[i], 1.0f, 1.0e-6);
      } else {
        BOOST_CHECK_CLOSE_FRACTION(image[i], expected, 1.0e-6);
      }
    }

    // With a zero, the lowest RMS is zero, so all factors become zero.
    image = aocommon::Image(kSize, kSize, 2.0f);
    image[kNanIndex] = kNan;
    image[kLowestIndex] = 0.0f;
    BOOST_CHECK_EQUAL(MakeRmsFactorImage(image, strength, log_receiver), 0.0);
    for (size_t i = 0; i != image.Size(); ++i) {
      if (i == kNanIndex) {
        BOOST_CHECK(std::isnan(image[i]));
      } else {
        BOOST_CHECK_EQUAL(image[i], 0.0f);
      }
    }
  }

  aocommon::Image image(kSize, kSize, 2.0f);
  image[0] = kNan;
  image[kLowestIndex] = 1.0f;
  BOOST_CHECK(std::isnan(MakeRmsFactorImage(image, 1.0, log_receiver)));
}

BOOST_AUTO_TEST_SUITE_END()
}  // namespace radler::math
