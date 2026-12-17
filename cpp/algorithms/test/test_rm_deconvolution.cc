#include <array>

#include <boost/test/unit_test.hpp>

#include <aocommon/logfilter.h>

#include "algorithms/ms_rm_deconvolution.h"
#include "algorithms/rm/rm_operations.h"

using radler::algorithms::rm::CImage;
using radler::algorithms::rm::Position;
using radler::algorithms::rm::ShrinkRmCube;
using radler::algorithms::rm::SubtractPsf;

namespace {
constexpr size_t kNRm = 4;
constexpr size_t kWidth = 6;
constexpr size_t kHeight = 8;
}  // namespace

BOOST_AUTO_TEST_SUITE(rm_deconvolution)

BOOST_AUTO_TEST_CASE(convolve_and_subtract_model) {
  using aocommon::Image;
  using aocommon::Polarization;

  constexpr std::array kPolarizations{Polarization::StokesQ,
                                      Polarization::StokesU};
  constexpr std::array kSidelobes{0.25f, -0.5f};
  radler::WorkTable table({}, kSidelobes.size(), kSidelobes.size());
  std::vector<Image> psfs;
  for (size_t channel = 0; channel != kSidelobes.size(); ++channel) {
    for (auto polarization : kPolarizations) {
      auto entry = std::make_unique<radler::WorkTableEntry>();
      entry->original_channel_index = channel;
      entry->polarization = polarization;
      entry->image_weight = 1.0;
      table.AddEntry(std::move(entry));
    }
    Image& psf = psfs.emplace_back(kWidth, kHeight, 0.0f);
    psf.Value(kWidth / 2, kHeight / 2) = 1.0f;
    psf.Value(kWidth / 2 + 1, kHeight / 2 + 1) = kSidelobes[channel];
    // This sidelobe falls outside the image for a component at x = 0.
    psf.Value(kWidth / 2 - 1, kHeight / 2) = 0.5f;
  }

  constexpr float kInitialResidual = 5.0f;
  radler::ImageSet residuals(table, true, {}, kWidth, kHeight);
  radler::ImageSet model = residuals.MakeUnsetCopy();
  residuals = kInitialResidual;
  model = 0.0f;
  for (size_t image = 0; image != model.Size(); ++image) {
    model[image].Value(0, 1) = static_cast<float>(image + 1);
  }

  radler::algorithms::rm::ConvolveAndSubtractModel(residuals, model, psfs, 2.0);

  for (size_t image = 0; image != model.Size(); ++image) {
    const float component = static_cast<float>(image + 1);
    Image expected(kWidth, kHeight, 0.0f);
    expected.Value(0, 1) = component;
    expected.Value(1, 2) =
        component * kSidelobes[image / kPolarizations.size()];
    for (size_t pixel = 0; pixel != expected.Size(); ++pixel) {
      BOOST_TEST_CONTEXT("Image " << image << ", pixel " << pixel) {
        BOOST_CHECK_SMALL(model[image][pixel] - expected[pixel], 1e-6f);
        BOOST_CHECK_SMALL(
            residuals[image][pixel] - (kInitialResidual - expected[pixel]),
            1e-6f);
      }
    }
  }
}

BOOST_AUTO_TEST_CASE(subtract_psf) {
  std::vector<CImage> residual(kNRm, CImage(kWidth, kHeight, 3.0f));
  std::vector<CImage> psf(kNRm, CImage(kWidth, kHeight, 1.0f));

  SubtractPsf(residual, psf, Position{0, 0}, 2.0f);
  for (size_t rm = 0; rm != kNRm; ++rm) {
    for (size_t y = 0; y != kHeight; ++y) {
      for (size_t x = 0; x != kWidth; ++x) {
        const bool inside_psf = rm < 2 && y < 4 && x < 3;
        const float expected = inside_psf ? 1.0f : 3.0f;
        BOOST_CHECK_CLOSE_FRACTION(residual[rm].Value(x, y).real(), expected,
                                   1e-6);
      }
    }
  }

  for (CImage& image : residual) {
    image = 3.0f;
  }
  SubtractPsf(residual, psf, Position{5 + 7 * kWidth, 3}, 2.0f);
  for (size_t rm = 0; rm != kNRm; ++rm) {
    for (size_t y = 0; y != kHeight; ++y) {
      for (size_t x = 0; x != kWidth; ++x) {
        const bool inside_psf = rm >= 1 && y >= 3 && x >= 2;
        const float expected = inside_psf ? 1.0f : 3.0f;
        BOOST_CHECK_CLOSE_FRACTION(residual[rm].Value(x, y).real(), expected,
                                   1e-6);
      }
    }
  }
}

BOOST_AUTO_TEST_CASE(subtract_smaller_psf) {
  constexpr size_t kPsfNrm = 2;
  constexpr size_t kPsfWidth = 4;
  constexpr size_t kPsfHeight = 6;
  std::vector<CImage> residual(kNRm, CImage(kWidth, kHeight, 3.0f));
  std::vector<CImage> psf(kPsfNrm, CImage(kPsfWidth, kPsfHeight, 0.0f));
  psf[kPsfNrm / 2][kPsfWidth / 2 + (kPsfHeight / 2) * kPsfWidth] = 1.0f;
  SubtractPsf(residual, psf, Position{3 + 4 * kWidth, 2}, 2.0f);
  for (size_t rm = 0; rm != kNRm; ++rm) {
    for (size_t y = 0; y != kHeight; ++y) {
      for (size_t x = 0; x != kWidth; ++x) {
        const bool is_changed = rm == 2 && x == 3 && y == 4;
        const float expected = is_changed ? 1.0f : 3.0f;
        const float result = residual[rm].Value(x, y).real();
        BOOST_TEST(std::abs(result - expected) < 1e-6,
                   "For x=" << x << ", y=" << y << ", rm=" << rm);
      }
    }
  }
}

BOOST_AUTO_TEST_CASE(shrink_rm_cube) {
  constexpr size_t kRmSize = 4;
  constexpr size_t kWidth = 6;
  constexpr size_t kHeight = 8;
  std::vector<CImage> rm_cube(kRmSize, CImage(kWidth, kHeight, 7.0f));
  rm_cube[kRmSize / 2].Value(kWidth / 2, kHeight / 2) = 11.0f;

  constexpr size_t kNewRmSize = kRmSize / 2;
  constexpr size_t kNewSpatialSize = kHeight / 2;
  rm_cube = ShrinkRmCube(rm_cube, kNewSpatialSize, kNewRmSize);
  BOOST_REQUIRE_EQUAL(rm_cube.size(), kNewRmSize);
  std::array<float, kNewSpatialSize * kNewSpatialSize> expected_other_slices;
  std::fill(expected_other_slices.begin(), expected_other_slices.end(), 7.0f);
  std::array<float, kNewSpatialSize* kNewSpatialSize> expected_centre_slice =
      expected_other_slices;
  constexpr size_t kMidX = kNewSpatialSize / 2;
  constexpr size_t kMidY = kNewSpatialSize / 2;
  expected_centre_slice[kMidY * kNewSpatialSize + kMidX] = 11.0f;

  for (size_t rm_index = 0; rm_index != kNewRmSize; ++rm_index) {
    const CImage& slice = rm_cube[rm_index];
    BOOST_REQUIRE_EQUAL(slice.Width(), kNewSpatialSize);
    BOOST_REQUIRE_EQUAL(slice.Height(), kNewSpatialSize);
    if (rm_index == kNewRmSize / 2) {
      BOOST_CHECK_EQUAL_COLLECTIONS(slice.begin(), slice.end(),
                                    expected_centre_slice.begin(),
                                    expected_centre_slice.end());
    } else {
      BOOST_CHECK_EQUAL_COLLECTIONS(slice.begin(), slice.end(),
                                    expected_other_slices.begin(),
                                    expected_other_slices.end());
    }
  }
}

/**
 * This is a slow test, so it is disabled by default.
 */
BOOST_AUTO_TEST_CASE(rm_transformation_speed, *boost::unit_test::disabled()) {
  constexpr size_t kNChannels = 256;
  constexpr size_t kWidth = 256;
  constexpr size_t kHeight = 256;
  radler::WorkTable table({}, kNChannels, kNChannels, 0);
  std::vector<double> frequencies;
  std::vector<float> weights;
  std::vector<double> ch_widths;
  for (size_t channel = 0; channel != kNChannels; ++channel) {
    const double start_freq = 130e6 + 0.2e6 * channel;
    const double end_freq = 130e6 + 0.2e6 * (channel + 1);

    frequencies.push_back((start_freq + end_freq) * 0.5);
    ch_widths.push_back(end_freq - start_freq);
    weights.push_back(1.0);

    std::unique_ptr<radler::WorkTableEntry> q =
        std::make_unique<radler::WorkTableEntry>();
    q->band_start_frequency = start_freq;
    q->band_end_frequency = end_freq;
    q->original_channel_index = channel;
    table.AddEntry(std::move(q));
    std::unique_ptr<radler::WorkTableEntry> u =
        std::make_unique<radler::WorkTableEntry>();
    u->band_start_frequency = start_freq;
    u->band_end_frequency = end_freq;
    u->original_channel_index = channel;
    table.AddEntry(std::move(u));
  }
  schaapcommon::fitters::RmFitter rm_fitter(frequencies, weights, ch_widths);
  radler::ImageSet image_set(table, true, {}, kWidth, kHeight);
  for (size_t image_index = 0; image_index != image_set.Size(); ++image_index) {
    image_set[image_index] = image_index % 7;
  }
  std::vector<CImage> destination1;
  for (size_t i = 0; i != rm_fitter.GetNPhi(); ++i) {
    destination1.emplace_back(kWidth, kHeight, 0.0);
  }
  std::vector<CImage> destination2 = destination1;

  aocommon::Logger::Info << "NPhi = " << rm_fitter.GetNPhi() << '\n';
  const size_t end_rm = rm_fitter.GetNPhi() / 24;

  aocommon::Logger::SetLogTime(true);
  aocommon::Logger::Info << "PartiallyTransformImageToRm():\n";
  radler::algorithms::rm::PartiallyTransformImageToRmByPixel(
      destination1, rm_fitter, image_set, 0, end_rm, true);
  aocommon::Logger::Info << "PartiallyTransformImageToRmBySlice():\n";
  radler::algorithms::rm::PartiallyTransformImageToRmBySlice(
      destination2, rm_fitter, image_set, 0, end_rm, true);
  aocommon::Logger::Info << "Finished.\n";

  for (size_t rm_index = 0; rm_index != end_rm; ++rm_index) {
    for (size_t pixel_index = 0; pixel_index != destination1[rm_index].Size();
         ++pixel_index) {
      const std::complex<float> a = destination1[rm_index][pixel_index];
      const std::complex<float> b = destination2[rm_index][pixel_index];
      BOOST_CHECK_LT(std::abs(a - b), 1e-6);
    }
  }
}

BOOST_AUTO_TEST_CASE(rm_transformation_by_slice) {
  constexpr size_t kNChannels = 8;
  constexpr size_t kWidth = 12;
  constexpr size_t kHeight = 10;

  radler::WorkTable table({}, kNChannels, kNChannels, 0);
  std::vector<double> frequencies;
  std::vector<float> weights;
  std::vector<double> ch_widths;

  for (size_t channel = 0; channel != kNChannels; ++channel) {
    const double start_freq = 130e6 + 0.2e6 * channel;
    const double end_freq = 130e6 + 0.2e6 * (channel + 1);

    frequencies.push_back((start_freq + end_freq) * 0.5);
    ch_widths.push_back(end_freq - start_freq);
    weights.push_back(1.0);

    std::unique_ptr<radler::WorkTableEntry> q =
        std::make_unique<radler::WorkTableEntry>();
    q->band_start_frequency = start_freq;
    q->band_end_frequency = end_freq;
    q->original_channel_index = channel;
    table.AddEntry(std::move(q));

    std::unique_ptr<radler::WorkTableEntry> u =
        std::make_unique<radler::WorkTableEntry>();
    u->band_start_frequency = start_freq;
    u->band_end_frequency = end_freq;
    u->original_channel_index = channel;
    table.AddEntry(std::move(u));
  }

  schaapcommon::fitters::RmFitter rm_fitter(frequencies, weights, ch_widths);
  radler::ImageSet image_set(table, true, {}, kWidth, kHeight);

  // Fill the Q and U images with different, non-constant values.
  for (size_t image_index = 0; image_index != image_set.Size(); ++image_index) {
    for (size_t pixel = 0; pixel != image_set[image_index].Size(); ++pixel) {
      image_set[image_index][pixel] =
          static_cast<float>((image_index + 1) * (pixel % 13 + 1)) * 0.1f;
    }
  }

  const size_t n_phi = rm_fitter.GetNPhi();
  BOOST_REQUIRE_GT(n_phi, 2);

  const size_t start_phi = 1;
  const size_t end_phi = n_phi - 1;

  // Initialize both destination cubes with non-zero values.
  constexpr std::complex<float> kInitialValue{3.0f, -2.0f};
  std::vector<CImage> destination1;
  for (size_t i = 0; i != n_phi; ++i) {
    destination1.emplace_back(kWidth, kHeight, kInitialValue);
  }
  std::vector<CImage> destination2 = destination1;

  radler::algorithms::rm::PartiallyTransformImageToRmByPixel(
      destination1, rm_fitter, image_set, start_phi, end_phi, false);
  radler::algorithms::rm::PartiallyTransformImageToRmBySlice(
      destination2, rm_fitter, image_set, start_phi, end_phi, false);

  for (size_t rm_index = 0; rm_index != n_phi; ++rm_index) {
    for (size_t pixel_index = 0; pixel_index != destination1[rm_index].Size();
         ++pixel_index) {
      const std::complex<float> a = destination1[rm_index][pixel_index];
      const std::complex<float> b = destination2[rm_index][pixel_index];

      if (rm_index >= start_phi && rm_index < end_phi) {
        BOOST_CHECK_LT(std::abs(a - b), 1e-5);
      } else {
        BOOST_CHECK_EQUAL(a, kInitialValue);
        BOOST_CHECK_EQUAL(b, kInitialValue);
      }
    }
  }
}

BOOST_AUTO_TEST_CASE(multiscale_threshold_countdown) {
  using aocommon::Polarization;
  using schaapcommon::fitters::SpectralFitter;
  using schaapcommon::fitters::SpectralFittingMode;

  constexpr size_t kImageSize = 8;
  constexpr size_t kNChannels = 4;
  constexpr size_t kCountdownPasses = 10;
  constexpr size_t kNSources = 1 + kCountdownPasses + 1;
  const std::vector<double> frequencies{130e6, 131e6, 132e6, 133e6};
  const std::vector<float> weights(kNChannels, 1.0f);
  radler::WorkTable table({}, kNChannels, kNChannels);
  for (size_t channel = 0; channel != kNChannels; ++channel) {
    for (const auto polarization :
         {Polarization::StokesQ, Polarization::StokesU}) {
      auto entry = std::make_unique<radler::WorkTableEntry>();
      entry->original_channel_index = channel;
      entry->polarization = polarization;
      entry->image_weight = weights[channel];
      table.AddEntry(std::move(entry));
    }
  }
  radler::ImageSet input(table, true,
                         {Polarization::StokesQ, Polarization::StokesU},
                         kImageSize, kImageSize);
  for (size_t image = 0; image != input.Size(); ++image) {
    for (size_t pixel = 0; pixel != input[image].Size(); ++pixel) {
      input[image][pixel] = 0.01f * (pixel % 5);
    }
  }

  // Each pass removes one source at a distinct Faraday depth. The brightest
  // source is cleaned before the countdown starts, and one source remains
  // above the threshold after the countdown expires.
  const schaapcommon::fitters::RmFitter rm_fitter(frequencies, weights);
  constexpr size_t kPhiStride = 3;
  BOOST_REQUIRE_LT((kNSources - 1) * kPhiStride, rm_fitter.GetNPhi());
  std::array<float, 2 * kNChannels> spectrum;
  for (size_t source = 0; source != kNSources; ++source) {
    rm_fitter.EvaluateRm(spectrum, source * kPhiStride,
                         source == 0 ? 2.0f : 1.0f);
    for (size_t image = 0; image != input.Size(); ++image) {
      input[image].Value(2 + source % 5, 2 + source / 5) = spectrum[image];
    }
  }
  aocommon::Image psf(kImageSize, kImageSize, 0.0f);
  psf.Value(kImageSize / 2, kImageSize / 2) = 1.0f;
  const std::vector<aocommon::Image> psfs(kNChannels, psf);
  const auto [mean, stddev] = radler::algorithms::rm::AbsMeanAndStdDevEstimates(
      radler::algorithms::rm::TransformImageToRm(rm_fitter, input));
  BOOST_REQUIRE_GT(stddev, 0.0f);

  aocommon::LogFilter log_receiver(aocommon::LogLevel::kWarning);
  for (const bool final_stage : {false, true}) {
    constexpr float kThreshold = 0.69f;
    const float major_loop_gain = final_stage ? 1.0f : 0.52f;
    radler::Settings::Multiscale settings;
    settings.scale_list = {0.0};
    radler::algorithms::MsRmDeconvolution algorithm(
        settings, final_stage ? (kThreshold - mean) / stddev : 0.0f, 1.0, 1.0,
        1.0);
    algorithm.SetLogReceiver(log_receiver);
    algorithm.SetSpectralFitter(
        std::make_unique<SpectralFitter>(SpectralFittingMode::kRotationMeasure,
                                         1, frequencies, weights),
        2);
    algorithm.SetMajorLoopGain(major_loop_gain);
    algorithm.SetMinorLoopGain(1.0f);
    algorithm.SetMaxIterations(20);
    radler::ImageSet residual(input);
    radler::ImageSet model(input.MakeUnsetCopy());
    model = 0.0f;

    BOOST_TEST_CONTEXT(
        (final_stage ? "Final threshold" : "Major-loop threshold")) {
      const auto result =
          algorithm.ExecuteMajorIteration(residual, model, psfs);
      BOOST_REQUIRE(result.starting_peak_value);
      const float major_threshold =
          (1.0f - major_loop_gain) * (*result.starting_peak_value - mean) +
          mean;
      BOOST_CHECK_EQUAL(algorithm.IterationNumber(), 1 + kCountdownPasses);
      BOOST_CHECK_GT(result.final_peak_value,
                     final_stage ? kThreshold : major_threshold);
      BOOST_CHECK(result.another_iteration_required);
    }
  }
}

BOOST_AUTO_TEST_SUITE_END()
