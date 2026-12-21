// SPDX-License-Identifier: LGPL-3.0-only

#include "radler.h"

#include <array>
#include <cassert>
#include <cmath>
#include <filesystem>
#include <limits>
#include <sstream>

#include <boost/test/unit_test.hpp>
#include <boost/test/data/test_case.hpp>

#include <aocommon/fits/fitsreader.h>
#include <aocommon/fits/fitswriter.h>
#include <aocommon/image.h>
#include <aocommon/logger.h>

#include "settings.h"
#include "test_config.h"
#include "utils/load_and_store_image_accessor.h"
#include "utils/load_image_accessor.h"

namespace radler {
/**
 * @brief Boost customization point for logging. See:
 * https://www.boost.org/doc/libs/1_64_0/libs/test/doc/html/boost_test/test_output/test_tools_support_for_logging/testing_tool_output_disable.html
 */
std::ostream& boost_test_print_type(std::ostream& stream,
                                    const AlgorithmType& algorithm_type) {
  switch (algorithm_type) {
    case AlgorithmType::kGenericClean:
      stream << "Generic clean";
      break;
    case AlgorithmType::kAdaptiveScalePixel:
      stream << "Adaptive scale pixel clean";
      break;
    case AlgorithmType::kMultiscale:
      stream << "Multi-scale clean";
      break;
    case AlgorithmType::kMoreSane:
      stream << "More sane clean";
      break;
    case AlgorithmType::kIuwt:
      stream << "Iuwt clean";
      break;
    case AlgorithmType::kPython:
      stream << "Python based deconvolver";
      break;
    case AlgorithmType::kRmDeconvolution:
      stream << "Rotation measure deconvolution";
      break;
    case AlgorithmType::kMsRmDeconvolution:
      stream << "Multi-scale rotation measure deconvolution";
      break;
  }
  return stream;
}

namespace {
const std::size_t kWidth = 64;
const std::size_t kHeight = 64;
const double kBeamSize = 0.0;
const double kPixelScale = 1.0 / 60.0 * (M_PI / 180.0);  // 1amin in rad

void FillPsfAndResidual(aocommon::Image& psf_image,
                        aocommon::Image& residual_image, float factor,
                        int shift_x = 0, int shift_y = 0) {
  assert(psf_image.Size() == residual_image.Size());

  // Shift should leave room for at least one index left, right, above and below
  assert(std::abs(shift_x) < (residual_image.Width() / 2 - 1));
  assert(std::abs(shift_y) < (residual_image.Height() / 2 - 1));

  const size_t center_pixel = kHeight / 2 * kWidth + kWidth / 2;
  const size_t shifted_center_pixel =
      (kHeight / 2 + shift_y) * kWidth + (kWidth / 2 + shift_x);

  // Initialize PSF image
  psf_image = 0.0;
  psf_image[center_pixel] = 1.0;
  psf_image[center_pixel - 1] = 0.25;
  psf_image[center_pixel + 1] = 0.5;
  psf_image[center_pixel - kWidth] = 0.4;
  psf_image[center_pixel + kWidth] = 0.6;

  // Initialize residual image
  residual_image = 0.0;
  residual_image[shifted_center_pixel] = 1.0 * factor;
  residual_image[shifted_center_pixel - 1] = 0.25 * factor;
  residual_image[shifted_center_pixel + 1] = 0.5 * factor;
  residual_image[shifted_center_pixel - kWidth] = 0.4 * factor;
  residual_image[shifted_center_pixel + kWidth] = 0.6 * factor;
}
}  // namespace

struct SettingsFixture {
  SettingsFixture() {
    settings.trimmed_image_width = kWidth;
    settings.trimmed_image_height = kHeight;
    settings.pixel_scale.x = kPixelScale;
    settings.pixel_scale.y = kPixelScale;
    settings.minor_iteration_count = 1000;
    settings.absolute_threshold = 1.0e-8;
  }

  Settings settings;
};

constexpr std::array<AlgorithmType, 3> kAlgorithmTypes{
    AlgorithmType::kGenericClean, AlgorithmType::kMultiscale,
    AlgorithmType::kAdaptiveScalePixel
    /* Fails AlgorithmType::kIuwt */
};

BOOST_AUTO_TEST_SUITE(radler)

// Initialise Radler in the most basic way possible and do some basic checks.
// https://gitlab.com/ska-telescope/sdp/ska-sdp-spack/-/tree/main/packages/radler
// contains a copy of this test, since it's also a good smoke test.
BOOST_FIXTURE_TEST_CASE(constructor_worktable, SettingsFixture) {
  std::vector<PsfOffset> psf_offsets = {PsfOffset(0, 0)};
  const std::size_t kNOriginalGroups = 0;
  const std::size_t kNDeconvolutionGroups = 0;
  const std::size_t kChannelIndexOffset = 0;

  auto work_table =
      std::make_unique<WorkTable>(std::move(psf_offsets), kNOriginalGroups,
                                  kNDeconvolutionGroups, kChannelIndexOffset);
  Radler radler(settings, std::move(work_table), kBeamSize);
  BOOST_CHECK(radler.IsInitialized());
  BOOST_CHECK_EQUAL(radler.IterationNumber(), 0);
}

BOOST_FIXTURE_TEST_CASE(ms_rm_with_flagged_channel, SettingsFixture) {
  using aocommon::Image;
  using aocommon::Polarization;
  using schaapcommon::fitters::SpectralFittingMode;

  settings.algorithm_type = AlgorithmType::kMsRmDeconvolution;
  settings.spectral_fitting.mode = SpectralFittingMode::kRotationMeasure;
  settings.linked_polarizations = {Polarization::StokesQ,
                                   Polarization::StokesU};
  settings.squared_joins = true;
  settings.multiscale.scale_list = {0.0};
  settings.thread_count = 1;
  settings.minor_loop_gain = 0.5;
  settings.minor_iteration_count = 2;

  constexpr size_t kNChannels = 3;
  constexpr size_t kFlaggedChannel = 1;
  auto table = std::make_unique<WorkTable>(std::vector<PsfOffset>{}, kNChannels,
                                           kNChannels);
  const size_t center = kHeight / 2 * kWidth + kWidth / 2;
  Image psf(kWidth, kHeight, 0.0f);
  psf[center] = 1.0f;
  std::vector<Image> residuals(2 * kNChannels, Image(kWidth, kHeight));
  std::vector<Image> models(2 * kNChannels, Image(kWidth, kHeight, 0.0f));
  for (size_t channel = 0; channel != kNChannels; ++channel) {
    for (size_t pol = 0; pol != 2; ++pol) {
      const size_t index = 2 * channel + pol;
      Image& residual = residuals[index];
      auto entry = std::make_unique<WorkTableEntry>();
      entry->original_channel_index = channel;
      entry->polarization =
          pol == 0 ? Polarization::StokesQ : Polarization::StokesU;
      entry->band_start_frequency = entry->band_end_frequency =
          130e6 + channel * 1e6;
      if (channel == kFlaggedChannel) {
        entry->image_weight = 0.0;
        residual = std::numeric_limits<float>::quiet_NaN();
      } else {
        entry->image_weight = 1.0;
        for (size_t pixel = 0; pixel != residual.Size(); ++pixel) {
          residual[pixel] = 0.001f * (pixel % 5);
        }
        residual[center] = pol == 0 ? 1.0f : 0.5f;
      }
      if (pol == 0) {
        entry->psf_accessors.emplace_back(
            std::make_unique<utils::LoadOnlyImageAccessor>(psf));
      }
      entry->residual_accessor =
          std::make_unique<utils::LoadAndStoreImageAccessor>(residual);
      entry->model_accessor =
          std::make_unique<utils::LoadAndStoreImageAccessor>(models[index]);
      table->AddEntry(std::move(entry));
    }
  }

  std::ostringstream log;
  Radler radler(settings, std::move(table), kBeamSize, log);
  bool another_iteration_required = false;
  radler.Perform(another_iteration_required, 1);

  BOOST_TEST_CONTEXT(log.str()) {
    BOOST_REQUIRE_EQUAL(radler.IterationNumber(), 2);
    BOOST_CHECK_CLOSE_FRACTION(models[0][center], 0.75f, 1e-5f);
    BOOST_CHECK_CLOSE_FRACTION(residuals[0][center], 0.25f, 1e-5f);
  }

  aocommon::Logger::SetVerbosity(aocommon::LogVerbosityLevel::kNormal);
  log.str("");
  radler.ReportCleaningStatistics();
  BOOST_CHECK_NE(
      log.str().find("Multi-scale RM cleaning summary (Faraday domain)"),
      std::string::npos);
  BOOST_CHECK_NE(log.str().find("Total: 2 components"), std::string::npos);
}

BOOST_FIXTURE_TEST_CASE(parallel_multiscale_cleaning_statistics,
                        SettingsFixture) {
  settings.algorithm_type = AlgorithmType::kMultiscale;
  settings.multiscale.scale_list = {0.0};
  settings.thread_count = 2;
  settings.parallel.grid_width = 2;
  settings.parallel.max_threads = 2;
  settings.minor_loop_gain = 0.5;
  settings.major_loop_gain = 0.4;
  settings.initial_iteration_boost = 1.0;

  aocommon::Image psf(kWidth, kHeight, 0.0f);
  psf.Value(kWidth / 2, kHeight / 2) = 1.0f;
  aocommon::Image residual(kWidth, kHeight, 0.0f);
  residual.Value(kWidth / 4, kHeight / 2) = 1.0f;
  residual.Value(3 * kWidth / 4, kHeight / 2) = 1.0f;
  aocommon::Image model(kWidth, kHeight, 0.0f);

  aocommon::Logger::SetVerbosity(aocommon::LogVerbosityLevel::kNormal);
  std::ostringstream log;
  Radler radler(settings, psf, residual, model, kBeamSize,
                aocommon::Polarization::StokesI, log);
  log.str("");
  radler.ReportCleaningStatistics();
  BOOST_CHECK(log.str().empty());

  bool another_iteration_required = false;
  radler.Perform(another_iteration_required, 1);
  BOOST_REQUIRE(another_iteration_required);
  radler.Perform(another_iteration_required, 2);
  radler.FreeDeconvolutionAlgorithms();
  BOOST_CHECK_EQUAL(log.str().find("cleaning summary"), std::string::npos);

  const std::string expected =
      "Multi-scale cleaning summary:\n"
      "- Scale 0 px, components cleaned: 4 (1.5 Jy)\n"
      "Total: 4 components (1.5 Jy)\n";
  log.str("");
  radler.ReportCleaningStatistics();
  BOOST_CHECK_EQUAL(log.str(), expected);
  log.str("");
  radler.ReportCleaningStatistics();
  BOOST_CHECK_EQUAL(log.str(), expected);
}

BOOST_DATA_TEST_CASE_F(SettingsFixture, centered_source,
                       boost::unit_test::data::make(kAlgorithmTypes),
                       algorithm_type) {
  // The tested function will output log messages. Unit tests shouldn't output
  // to stdout, so prevent the logged output from appearing:
  aocommon::Logger::SetVerbosity(aocommon::LogVerbosityLevel::kQuiet);
  settings.algorithm_type = algorithm_type;

  aocommon::Image psf_image(kWidth, kHeight);
  aocommon::Image residual_image(kWidth, kHeight);
  aocommon::Image model_image(kWidth, kHeight, 0.0);

  const float scale_factor = 2.5;
  const size_t center_pixel = kHeight / 2 * kWidth + kWidth / 2;

  FillPsfAndResidual(psf_image, residual_image, scale_factor);

  bool reached_threshold = false;
  const std::size_t iteration_number = 1;
  Radler radler(settings, psf_image, residual_image, model_image, kBeamSize);
  radler.Perform(reached_threshold, iteration_number);

  for (size_t i = 0; i != residual_image.Size(); ++i) {
    BOOST_CHECK_SMALL(residual_image[i], 2.0e-6f);
    if (i == center_pixel) {
      BOOST_CHECK_CLOSE(model_image[i], psf_image[i] * scale_factor, 1.0e-4);
    } else {
      BOOST_CHECK_SMALL(model_image[i], 2.0e-6f);
    }
  }
}

BOOST_DATA_TEST_CASE_F(SettingsFixture, offcentered_source,
                       boost::unit_test::data::make(kAlgorithmTypes),
                       algorithm_type) {
  // The tested function will output log messages. Unit tests shouldn't output
  // to stdout, so prevent the logged output from appearing:
  aocommon::Logger::SetVerbosity(aocommon::LogVerbosityLevel::kQuiet);
  settings.algorithm_type = algorithm_type;
  aocommon::Image psf_image(kWidth, kHeight);
  aocommon::Image residual_image(kWidth, kHeight);
  aocommon::Image model_image(kWidth, kHeight, 0.0);

  const float scale_factor = 2.5;
  const int shift_x = 7;
  const int shift_y = -11;
  const size_t center_pixel = kHeight / 2 * kWidth + kWidth / 2;
  const size_t shifted_center_pixel =
      (kHeight / 2 + shift_y) * kWidth + (kWidth / 2 + shift_x);

  FillPsfAndResidual(psf_image, residual_image, scale_factor, shift_x, shift_y);

  bool reached_threshold = false;
  const std::size_t iteration_number = 1;
  Radler radler(settings, psf_image, residual_image, model_image, kBeamSize);
  radler.Perform(reached_threshold, iteration_number);

  for (size_t i = 0; i != residual_image.Size(); ++i) {
    BOOST_CHECK_SMALL(residual_image[i], 2.0e-6f);
    if (i == shifted_center_pixel) {
      BOOST_CHECK_CLOSE(model_image[i], psf_image[center_pixel] * scale_factor,
                        1.0e-4);
    } else {
      BOOST_CHECK_SMALL(model_image[i], 2.0e-6f);
    }
  }
}

BOOST_AUTO_TEST_CASE(diffuse_source) {
  // The tested function will output log messages. Unit tests shouldn't output
  // to stdout, so prevent the logged output from appearing:
  aocommon::Logger::SetVerbosity(aocommon::LogVerbosityLevel::kQuiet);
  aocommon::FitsReader imgReader(VELA_DIRTY_IMAGE_PATH);
  aocommon::FitsReader psfReader(VELA_PSF_PATH);

  aocommon::Image psf_image(psfReader.ImageWidth(), psfReader.ImageHeight());
  aocommon::Image residual_image(imgReader.ImageWidth(),
                                 imgReader.ImageHeight());
  aocommon::Image model_image(imgReader.ImageWidth(), imgReader.ImageHeight(),
                              0.0);

  imgReader.Read(residual_image.Data());
  psfReader.Read(psf_image.Data());

  const double max_dirty_image = residual_image.Max();
  const double rms_dirty_image = residual_image.RMS();

  Settings settings;
  settings.algorithm_type = AlgorithmType::kMultiscale;
  settings.absolute_threshold = 1.0e-8;
  settings.major_iteration_count = 30;
  settings.pixel_scale.x = imgReader.PixelSizeX();
  settings.pixel_scale.y = imgReader.PixelSizeY();
  settings.trimmed_image_width = imgReader.ImageWidth();
  settings.trimmed_image_height = imgReader.ImageHeight();
  settings.minor_iteration_count = 300;
  settings.minor_loop_gain = 0.8;
  settings.auto_mask_sigma = 4.0;

  const double beamScale = imgReader.BeamMajorAxisRad();

  Radler radler(settings, psf_image, residual_image, model_image, beamScale);

  bool reached_threshold = false;
  const std::size_t iteration_number = 1;
  radler.Perform(reached_threshold, iteration_number);

  BOOST_CHECK_LE(radler.IterationNumber(), settings.minor_iteration_count);
  BOOST_CHECK_GE(radler.IterationNumber(), 100);

  const double max_residual = residual_image.Max();
  const double rms_residual = residual_image.RMS();

  // Checks that RMS value in residual image went down at least by 25%. A
  // reduction is expected as we remove the peaks from the dirty image.
  BOOST_CHECK_LT(rms_residual, 0.75 * rms_dirty_image);

  // Checks that the components in the dirty image are reduced in the first
  // iteration. We expect the highest peak to be reduced by 90% in this case.
  BOOST_CHECK_LT(max_residual, 0.1 * max_dirty_image);
}

BOOST_DATA_TEST_CASE(scale_mask,
                     boost::unit_test::data::make({1, 2}) *
                         boost::unit_test::data::make({false, true}),
                     grid_size, use_auto_mask) {
  aocommon::Logger::SetVerbosity(aocommon::LogVerbosityLevel::kQuiet);
  constexpr size_t kSize = 128;
  const auto in_box = [](size_t x, size_t y, size_t x0, size_t y0, size_t x1,
                         size_t y1) {
    return x >= x0 && x < x1 && y >= y0 && y < y1;
  };
  const auto add_gaussian = [&](aocommon::Image& image, double cx, double cy,
                                double sigma, double amplitude) {
    for (size_t y = 0; y != kSize; ++y) {
      for (size_t x = 0; x != kSize; ++x) {
        const double r2 = (x - cx) * (x - cx) + (y - cy) * (y - cy);
        image[y * kSize + x] +=
            amplitude * std::exp(-0.5 * r2 / (sigma * sigma));
      }
    }
  };

  // Left box allows only scale 0 (bit 0), right box allows scales 1-3
  // (bits 1-3), and the rest is masked.
  aocommon::Image mask(kSize, kSize, 0.0f);
  for (size_t y = 48; y != 80; ++y) {
    for (size_t x = 16; x != 48; ++x) mask[y * kSize + x] = 1.0f;
    for (size_t x = 80; x != 112; ++x) mask[y * kSize + x] = 14.0f;
  }
  const std::string mask_filename = "radler-test-scale-mask.fits";
  aocommon::FitsWriter writer;
  writer.SetImageDimensions(kSize, kSize, kPixelScale, kPixelScale);
  writer.Write(mask_filename, mask.Data());

  Settings settings;
  settings.algorithm_type = AlgorithmType::kMultiscale;
  settings.trimmed_image_width = kSize;
  settings.trimmed_image_height = kSize;
  settings.pixel_scale.x = kPixelScale;
  settings.pixel_scale.y = kPixelScale;
  settings.minor_iteration_count = 2000;
  settings.absolute_threshold = 1.0e-3;
  settings.parallel.grid_width = grid_size;
  settings.parallel.grid_height = grid_size;
  // Scales 0, 6, 12 and 24 pixels, which keeps the components of the right
  // box out of the left half of the image.
  settings.multiscale.max_scales = 4;
  settings.multiscale.scale_mask_filename = mask_filename;
  if (use_auto_mask) settings.auto_mask_sigma = 3.0;

  aocommon::Image psf_image(kSize, kSize, 0.0f);
  add_gaussian(psf_image, kSize / 2, kSize / 2, 1.5, 1.0);
  aocommon::Image residual_image(kSize, kSize, 0.0f);
  add_gaussian(residual_image, 32, 64, 5.0, 1.0);
  add_gaussian(residual_image, 96, 64, 5.0, 1.0);
  // The brightest source is outside the mask.
  add_gaussian(residual_image, 20, 20, 3.0, 2.0);
  const aocommon::Image dirty_image = residual_image;
  aocommon::Image model_image(kSize, kSize, 0.0f);

  Radler radler(settings, psf_image, residual_image, model_image,
                3.0 * kPixelScale);
  bool reached_threshold = false;
  radler.Perform(reached_threshold, 1);
  std::filesystem::remove(mask_filename);

  // Multi-scale components are added by convolution, which leaves small values
  // across the model image.
  constexpr float kModelTolerance = 1.0e-4f;
  bool left_box_has_flux = false;
  bool right_box_has_extended_flux = false;
  for (size_t y = 0; y != kSize; ++y) {
    for (size_t x = 0; x != kSize; ++x) {
      const bool has_flux =
          std::fabs(model_image[y * kSize + x]) > kModelTolerance;
      if (x < kSize / 2) {
        // Only scale 0 is allowed in the left half, so components may not
        // extend outside the left box.
        if (in_box(x, y, 16, 48, 48, 80)) {
          left_box_has_flux = left_box_has_flux || has_flux;
        } else {
          BOOST_CHECK(!has_flux);
        }
      } else if (!in_box(x, y, 80, 48, 112, 80)) {
        right_box_has_extended_flux = right_box_has_extended_flux || has_flux;
      }
      if (in_box(x, y, 10, 10, 30, 30)) {
        BOOST_CHECK_SMALL(
            residual_image[y * kSize + x] - dirty_image[y * kSize + x],
            1.0e-4f);
      }
    }
  }
  BOOST_CHECK(left_box_has_flux);
  BOOST_CHECK(right_box_has_extended_flux);
}

BOOST_AUTO_TEST_SUITE_END()
}  // namespace radler
