#include <numbers>

#include <boost/test/unit_test.hpp>

#include "algorithms/ms_rm_deconvolution.h"
#include "algorithms/parallel_deconvolution.h"

void CheckMultiscaleCleanSettings(size_t sub_image_grid_size) {
  using aocommon::Image;
  using aocommon::Polarization;
  using radler::algorithms::MsRmDeconvolution;
  using radler::algorithms::ParallelDeconvolution;
  using schaapcommon::fitters::SpectralFitter;
  using schaapcommon::fitters::SpectralFittingMode;

  constexpr size_t kWidth = 32;
  constexpr size_t kHeight = 16;
  constexpr size_t kNChannels = 3;
  constexpr size_t kFirstSource = kHeight / 2 * kWidth + kWidth / 4;
  constexpr size_t kSecondSource = kFirstSource + 2;
  constexpr double kMajorLoopGain = 0.2;
  // The multiscale substep uses the RMS of the real and imaginary planes.
  constexpr double kRmNormalization = 1.0 / std::numbers::sqrt2;
  const std::set<aocommon::Polarization> polarizations{Polarization::StokesQ,
                                                       Polarization::StokesU};

  radler::WorkTable table({}, kNChannels, kNChannels);
  for (size_t channel = 0; channel != kNChannels; ++channel) {
    for (aocommon::Polarization polarization : polarizations) {
      auto entry = std::make_unique<radler::WorkTableEntry>();
      entry->original_channel_index = channel;
      entry->polarization = polarization;
      entry->band_start_frequency = entry->band_end_frequency =
          130e6 + channel * 1e6;
      entry->image_weight = 1.0;
      table.AddEntry(std::move(entry));
    }
  }
  std::vector<double> frequencies;
  std::vector<float> weights;
  radler::ImageSet::CalculateDeconvolutionFrequencies(table, frequencies,
                                                      weights);
  radler::ImageSet residuals(table, true, polarizations, kWidth, kHeight);
  radler::ImageSet model(table, true, polarizations, kWidth, kHeight);
  residuals = 0.0f;
  model = 0.0f;
  for (size_t channel = 0; channel != kNChannels; ++channel) {
    residuals[2 * channel][kFirstSource] = 1.0f;
    residuals[2 * channel][kSecondSource] = 2.0f;
  }

  Image psf(kWidth, kHeight, 0.0f);
  psf.Value(kWidth / 2, kHeight / 2) = 1.0f;
  const std::vector<std::vector<Image>> psfs(
      1, std::vector<Image>(kNChannels, psf));

  radler::Settings settings;
  settings.algorithm_type = radler::AlgorithmType::kMsRmDeconvolution;
  settings.trimmed_image_width = kWidth;
  settings.trimmed_image_height = kHeight;
  settings.parallel.grid_width = sub_image_grid_size;
  settings.multiscale.scale_list = {0.0};
  aocommon::LogReceiver log;
  auto algorithm = std::make_unique<MsRmDeconvolution>(
      settings.multiscale, std::nullopt, 0.0, 1.0, 1.0);
  // For MSRM, the spectral fitter should be initialized with an RM fitter.
  algorithm->SetSpectralFitter(std::make_unique<SpectralFitter>(
                                   SpectralFittingMode::kRotationMeasure, 1,
                                   std::move(frequencies), std::move(weights)),
                               polarizations.size());
  algorithm->SetMinorLoopGain(0.5);
  algorithm->SetMajorLoopGain(kMajorLoopGain);
  algorithm->SetMaxIterations(2);
  algorithm->SetLogReceiver(log);

  ParallelDeconvolution deconvolution(settings, log);
  deconvolution.SetAlgorithm(std::move(algorithm));

  aocommon::UVector<bool> first_mask(kWidth * kHeight, false);
  first_mask[kFirstSource] = true;
  deconvolution.SetCleanMask(first_mask.data());
  const auto first_result = deconvolution.ExecuteMajorIteration(
      residuals, model, psfs, table.PsfOffsets(), kMajorLoopGain);
  BOOST_CHECK(first_result.another_iteration_required);
  BOOST_CHECK_EQUAL(deconvolution.FirstAlgorithm().IterationNumber(), 1);
  BOOST_CHECK_CLOSE_FRACTION(model[0][kFirstSource], 0.5f, 1e-5f);
  BOOST_CHECK_SMALL(model[0][kSecondSource], 1e-5f);
  const auto& first_statistics = first_result.multiscale_statistics.Scales();
  BOOST_REQUIRE_EQUAL(first_statistics.count(0.0f), 1);
  BOOST_CHECK_EQUAL(first_statistics.at(0.0f).component_count, 1);
  BOOST_CHECK_CLOSE_FRACTION(first_statistics.at(0.0f).flux_cleaned,
                             0.5 * kRmNormalization, 1e-5);

  aocommon::UVector<bool> second_mask(kWidth * kHeight, false);
  second_mask[kSecondSource] = true;
  deconvolution.SetCleanMask(second_mask.data());
  const auto second_result = deconvolution.ExecuteMajorIteration(
      residuals, model, psfs, table.PsfOffsets(), kMajorLoopGain);
  BOOST_CHECK_GT(second_result.start_peak.ValueOr(0.0f),
                 first_result.start_peak.ValueOr(0.0f));
  BOOST_CHECK_EQUAL(deconvolution.FirstAlgorithm().IterationNumber(), 2);
  BOOST_CHECK_CLOSE_FRACTION(model[0][kFirstSource], 0.5f, 1e-5f);
  BOOST_CHECK_CLOSE_FRACTION(model[0][kSecondSource], 1.0f, 1e-5f);
  const auto& second_statistics = second_result.multiscale_statistics.Scales();
  BOOST_REQUIRE_EQUAL(second_statistics.count(0.0f), 1);
  BOOST_CHECK_EQUAL(second_statistics.at(0.0f).component_count, 1);
  BOOST_CHECK_CLOSE_FRACTION(second_statistics.at(0.0f).flux_cleaned,
                             kRmNormalization, 1e-5);
}

BOOST_AUTO_TEST_SUITE(ms_rm_deconvolution)

BOOST_AUTO_TEST_CASE(multiscale_refreshes_clean_mask) {
  CheckMultiscaleCleanSettings(1);
}

BOOST_AUTO_TEST_CASE(multiscale_parallel_refreshes_clean_settings,
                     *boost::unit_test::timeout(10)) {
  CheckMultiscaleCleanSettings(2);
}

BOOST_AUTO_TEST_SUITE_END()
