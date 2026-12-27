// SPDX-License-Identifier: LGPL-3.0-only

#include "radler.h"

#include <algorithm>
#include <bit>
#include <cmath>

#include <aocommon/fits/fitsreader.h>
#include <aocommon/fits/fitswriter.h>
#include <aocommon/image.h>
#include <aocommon/imagecoordinates.h>
#include <aocommon/units/fluxdensity.h>

#include <schaapcommon/math/convolution.h>
#include <schaapcommon/threading/recursivefor.h>
#include <schaapcommon/threading/staticfor.h>
#include <schaapcommon/threading/threadpool.h>
#include <schaapcommon/threading/recursivefor.h>

#include "image_set.h"
#include "make_algorithm.h"
#include "math/gain_calculations.h"
#include "math/rms_image.h"
#include "utils/casa_mask_reader.h"
#include "utils/load_image_accessor.h"
#include "utils/load_and_store_image_accessor.h"

using aocommon::FitsReader;
using aocommon::FitsWriter;
using aocommon::Image;
using aocommon::ImageCoordinates;
using aocommon::units::FluxDensity;
using schaapcommon::fitters::SpectralFittingMode;

namespace radler {

Radler::Radler(const Settings& settings, std::unique_ptr<WorkTable> table,
               double beam_size, std::ostream& log_stream)
    : Radler(settings, beam_size, log_stream) {
  InitializeDeconvolutionAlgorithm(std::move(table));
}

Radler::Radler(const Settings& settings, const aocommon::Image& psf_image,
               aocommon::Image& residual_image, aocommon::Image& model_image,
               double beam_size, aocommon::Polarization polarization,
               std::ostream& log_stream)
    : Radler(settings, beam_size, log_stream) {
  if (psf_image.Width() != settings.trimmed_image_width ||
      psf_image.Height() != settings.trimmed_image_height) {
    throw std::runtime_error("Mismatch in PSF image size");
  }

  if (residual_image.Width() != settings.trimmed_image_width ||
      residual_image.Height() != settings.trimmed_image_height) {
    throw std::runtime_error("Mismatch in residual image size");
  }

  if (model_image.Width() != settings.trimmed_image_width ||
      model_image.Height() != settings.trimmed_image_height) {
    throw std::runtime_error("Mismatch in model image size");
  }

  // Make WorkTable with just one entry
  const size_t n_original_channels = 1;
  const size_t n_deconvolution_channels = 1;
  auto table = std::make_unique<WorkTable>(
      std::vector<PsfOffset>{}, n_original_channels, n_deconvolution_channels);
  auto e = std::make_unique<WorkTableEntry>();
  e->polarization = polarization;
  e->image_weight = 1.0;
  e->psf_accessors.emplace_back(
      std::make_unique<radler::utils::LoadOnlyImageAccessor>(psf_image));
  e->residual_accessor =
      std::make_unique<radler::utils::LoadAndStoreImageAccessor>(
          residual_image);
  e->model_accessor =
      std::make_unique<radler::utils::LoadAndStoreImageAccessor>(model_image);
  table->AddEntry(std::move(e));
  InitializeDeconvolutionAlgorithm(std::move(table));
}

Radler::Radler(const Settings& settings, double beam_size,
               std::ostream& log_stream)
    : settings_(settings),
      log_receiver_(log_stream),
      parallel_deconvolution_(
          std::make_unique<algorithms::ParallelDeconvolution>(settings_,
                                                              log_receiver_)),
      multiscale_statistics_(
          std::make_unique<algorithms::MultiscaleStatistics>()),
      image_width_(settings_.trimmed_image_width),
      image_height_(settings_.trimmed_image_height),
      pixel_scale_x_(settings_.pixel_scale.x),
      pixel_scale_y_(settings_.pixel_scale.y),
      beam_size_(beam_size) {
  if (settings.spectral_fitting.mode ==
          schaapcommon::fitters::SpectralFittingMode::kForcedTerms &&
      settings.spectral_fitting.forced_filename.empty()) {
    throw std::runtime_error(
        "Forced fitting filename is required when forced fitting is enabled.");
  }

  if (settings.parallel.grid_width == 0) {
    throw std::runtime_error("parallel.grid_width must be larger than zero");
  }

  if (settings.parallel.grid_height == 0) {
    throw std::runtime_error("parallel.grid_height must be larger than zero");
  }

  if (settings.parallel.max_threads == 0) {
    throw std::runtime_error("parallel.max_threads must be larger than zero");
  }

  // Ensure that all FFTWF plan calls inside Radler are
  // thread safe.
  schaapcommon::math::MakeFftwfPlannerThreadSafe();
}

Radler::~Radler() { FreeDeconvolutionAlgorithms(); }

ComponentList Radler::GetComponentList() const {
  return parallel_deconvolution_->GetComponentList(*table_);
}

const algorithms::DeconvolutionAlgorithm& Radler::MaxScaleCountAlgorithm()
    const {
  return parallel_deconvolution_->MaxScaleCountAlgorithm();
}

void Radler::ReportCleaningStatistics() {
  const auto& scales = multiscale_statistics_->Scales();
  if (scales.empty()) return;

  if (settings_.algorithm_type == AlgorithmType::kMsRmDeconvolution) {
    log_receiver_.Info << "Multi-scale RM cleaning summary (Faraday domain):\n";
  } else {
    log_receiver_.Info << "Multi-scale cleaning summary:\n";
  }
  size_t total_components = 0;
  double total_flux = 0.0;
  for (const auto& [scale, statistics] : scales) {
    log_receiver_.Info << "- Scale " << scale << " px, components cleaned: "
                       << statistics.component_count << " ("
                       << FluxDensity::ToNiceString(statistics.flux_cleaned)
                       << ")\n";
    total_components += statistics.component_count;
    total_flux += statistics.flux_cleaned;
  }
  log_receiver_.Info << "Total: " << total_components << " components ("
                     << FluxDensity::ToNiceString(total_flux) << ")\n";
}

void Radler::SetAutoMaskMode(ImageSet& model_set, bool use_mask) {
  if (settings_.algorithm_type == AlgorithmType::kMultiscale) {
    parallel_deconvolution_->SetMultiscaleAutoMaskMode(!use_mask, use_mask);
  } else if (use_mask) {
    if (single_scale_auto_mask_.empty()) {
      // Generate the auto-mask from the model image(s)
      single_scale_auto_mask_.assign(image_width_ * image_height_, false);
      for (size_t image_index = 0; image_index != model_set.Size();
           ++image_index) {
        const aocommon::Image& image = model_set[image_index];
        for (size_t i = 0; i != image_width_ * image_height_; ++i) {
          if (std::isfinite(image[i]) && image[i] != 0.0)
            single_scale_auto_mask_[i] = true;
        }
      }
    }
    parallel_deconvolution_->SetCleanMask(single_scale_auto_mask_.data());
  } else {
    if (clean_mask_.empty())
      parallel_deconvolution_->SetCleanMask(nullptr);
    else
      parallel_deconvolution_->SetCleanMask(clean_mask_.data());
  }
}

void Radler::Perform(bool& another_iteration_required,
                     size_t major_iteration_number) {
  /**
   * Because functions like convolution in schaapcommon use parallelized fors,
   * and because these itself occur in the deconvolution of different sub-images
   * that may also be parallelized over, it is necessary to have a recursive for
   * alive so that all fors are scheduled through this recursive for.
   * Using RecursiveFor::GetSharedInstance ensures that concurrent Perform()
   * calls are also supported, even in different Radler instances.
   */
  std::shared_ptr<schaapcommon::RecursiveFor> recursive_for;
  if (settings_.thread_count > 1) {
    const size_t n_worker_threads =
        schaapcommon::ThreadPool::GetInstance().NThreads();
    if (settings_.thread_count > n_worker_threads) {
      log_receiver_.Warn
          << "Radler thread count (" << settings_.thread_count
          << ") is larger than the number of available worker threads ("
          << n_worker_threads << "). Parallel parts will run suboptimally.\n";
    }
    recursive_for = schaapcommon::RecursiveFor::GetSharedInstance();
  }

  assert(table_);
  table_->ValidatePsfs();

  log_receiver_.Info << " == Deconvolving (" << major_iteration_number
                     << ") ==\n";

  ImageSet residual_set(*table_, settings_.squared_joins,
                        settings_.linked_polarizations, image_width_,
                        image_height_);
  ImageSet model_set(*table_, settings_.squared_joins,
                     settings_.linked_polarizations, image_width_,
                     image_height_);

  // Residual, model and PSF loads are independent: run them on the thread pool,
  // limited by the thread settings (sequential if 1). Each load uses a single
  // scratch image, so extra memory does not grow with the number of channels.
  log_receiver_.Debug << "Loading residual, model and PSF images...\n";
  std::vector<std::vector<aocommon::Image>> psf_images;
  const size_t max_load_threads =
      std::min(settings_.parallel.max_threads, settings_.thread_count);
  schaapcommon::RunConstrainedStaticFor<size_t>(
      0, 3, max_load_threads, [&](size_t start, size_t end) {
        for (size_t task = start; task != end; ++task) {
          if (task == 0) {
            residual_set.LoadAndAverage(true);
          } else if (task == 1) {
            model_set.LoadAndAverage(false);
          } else {
            psf_images = residual_set.LoadAndAveragePsfs();
          }
        }
      });

  Image integrated(image_width_, image_height_);
  residual_set.GetIntegrated(integrated);
  log_receiver_.Debug << "Calculating standard deviation...\n";
  const std::pair<float, float> median_and_stddev =
      integrated.MedianAndStdDevFromMAD();
  double stddev = median_and_stddev.second;
  log_receiver_.Info << "Estimated standard deviation of background noise: "
                     << FluxDensity::ToNiceString(median_and_stddev.second)
                     << '\n';
  const bool auto_mask_is_enabled =
      settings_.auto_mask_sigma || settings_.absolute_auto_mask_threshold;
  if (auto_mask_is_enabled && auto_mask_is_finished_) {
    // Once the auto-mask is used, a more aggressive gain value can be used.
    // This decreases the number of required minor iterations a bit.
    parallel_deconvolution_->SetMinorLoopGain(
        std::min(1.0, settings_.minor_loop_gain * 2.0));
    // When we are in the second phase of automasking, don't use
    // the RMS background anymore
    parallel_deconvolution_->SetRmsFactorImage(Image());
    // Component optimization is only performed after the mask is complete
    if (settings_.component_optimization_algorithm !=
        OptimizationAlgorithm::kClean) {
      parallel_deconvolution_->SetComponentOptimization(
          settings_.component_optimization_algorithm);
    }
  } else {
    parallel_deconvolution_->SetMinorLoopGain(settings_.minor_loop_gain);
    Image rms_image;
    if (!settings_.local_rms.image.empty()) {
      rms_image = Image(image_width_, image_height_);
      FitsReader reader(settings_.local_rms.image);
      reader.Read(rms_image.Data());
      stddev = math::rms_image::MakeRmsFactorImage(
          rms_image, settings_.local_rms.strength, log_receiver_);
      parallel_deconvolution_->SetRmsFactorImage(std::move(rms_image));
    } else if (settings_.local_rms.method != LocalRmsMethod::kNone) {
      log_receiver_.Debug << "Constructing local RMS image...\n";
      // TODO this should use full beam parameters
      switch (settings_.local_rms.method) {
        case LocalRmsMethod::kNone:
          assert(false);
          break;
        case LocalRmsMethod::kRmsWindow:
          math::rms_image::Make(
              rms_image, integrated, settings_.local_rms.window, beam_size_,
              beam_size_, 0.0, pixel_scale_x_, pixel_scale_y_);
          break;
        case LocalRmsMethod::kRmsAndMinimumWindow:
          math::rms_image::MakeWithNegativityLimit(
              rms_image, integrated, settings_.local_rms.window, beam_size_,
              beam_size_, 0.0, pixel_scale_x_, pixel_scale_y_);
          break;
      }
      stddev = math::rms_image::MakeRmsFactorImage(
          rms_image, settings_.local_rms.strength, log_receiver_);
      parallel_deconvolution_->SetRmsFactorImage(std::move(rms_image));
    }
  }

  integrated.Reset();

  // When using squared joins, the stddev is not appropriate as a threshold,
  // because the whole image will have a positive mean(/median). It is probably
  // best to unconditionally add the mean, but at this point I didn't want to
  // change the behaviour for non-squared joins.
  const double threshold_bias =
      settings_.squared_joins ? median_and_stddev.first : 0.0;
  if (threshold_bias != 0.0) {
    log_receiver_.Info
        << "Adjusting the threshold to compensate for an image median of "
        << FluxDensity::ToNiceString(threshold_bias) << '\n';
  }

  // The threshold at which deconvolution is fully finished (including the
  // automasking stage)
  double final_threshold;
  if (settings_.auto_threshold_sigma) {
    final_threshold =
        std::max(stddev * (*settings_.auto_threshold_sigma) + threshold_bias,
                 settings_.absolute_threshold);
  } else {
    final_threshold = settings_.absolute_threshold;
  }
  if (auto_mask_is_enabled && !auto_mask_is_finished_) {
    const double combined_auto_mask_threshold = std::max(
        stddev * settings_.auto_mask_sigma.value_or(0.0) + threshold_bias,
        settings_.absolute_auto_mask_threshold.value_or(0.0));
    parallel_deconvolution_->SetThreshold(
        std::max(combined_auto_mask_threshold, settings_.absolute_threshold));
  } else if (settings_.auto_threshold_sigma) {
    parallel_deconvolution_->SetThreshold(final_threshold);
  }

  if (auto_mask_is_enabled) {
    SetAutoMaskMode(model_set, auto_mask_is_finished_);
  }

  const double major_loop_gain = math::gain_calculations::CalculateBoostedGain(
      settings_.major_loop_gain, settings_.initial_iteration_boost,
      major_iteration_number);
  if (major_loop_gain != settings_.major_loop_gain) {
    log_receiver_.Info << "Iteration " << major_iteration_number
                       << ": boosting major loop gain to " << major_loop_gain
                       << '\n';
  }

  algorithms::ParallelDeconvolutionResult result =
      parallel_deconvolution_->ExecuteMajorIteration(
          residual_set, model_set, psf_images, table_->PsfOffsets(),
          major_loop_gain);
  another_iteration_required = result.another_iteration_required;

  bool auto_mask_finished_now = false;
  if (!another_iteration_required && auto_mask_is_enabled &&
      !auto_mask_is_finished_) {
    log_receiver_.Info
        << "Auto-masking threshold reached; continuing next major "
           "iteration with deeper threshold and mask.\n";
    auto_mask_is_finished_ = true;
    another_iteration_required = true;
    auto_mask_finishing_iteration = major_iteration_number;
    auto_mask_finished_now = true;
  }

  if (another_iteration_required && settings_.major_iteration_count != 0 &&
      major_iteration_number >= settings_.major_iteration_count) {
    another_iteration_required = false;
    log_receiver_.Info << "Maximum number of major iterations was reached: not "
                          "continuing deconvolution.\n";
  }

  if (another_iteration_required && auto_mask_is_finished_ &&
      major_iteration_number - auto_mask_finishing_iteration >=
          settings_.major_auto_mask_iteration_count) {
    another_iteration_required = false;
    log_receiver_.Info
        << "Performed "
        << major_iteration_number - auto_mask_finishing_iteration
        << " major iterations after reaching the auto-mask threshold. "
           "The stopping criterion is "
        << settings_.major_auto_mask_iteration_count
        << ": not continuing deconvolution.\n";
  }

  if (another_iteration_required && settings_.minor_iteration_count != 0 &&
      parallel_deconvolution_->FirstAlgorithm().IterationNumber() >=
          settings_.minor_iteration_count) {
    another_iteration_required = false;
    log_receiver_.Info
        << "Maximum number of minor deconvolution iterations was reached: not "
           "continuing deconvolution.\n";
  }

  if (settings_.major_iteration_strategy != MajorIterationStrategy::kNormal &&
      another_iteration_required && auto_mask_is_enabled &&
      (!auto_mask_is_finished_ || auto_mask_finished_now)) {
    log_receiver_.Info
        << "Continuing image-based deconvolution with auto-mask.\n";

    double continued_loop_gain;
    double achieved_gain;
    std::tie(achieved_gain, continued_loop_gain) =
        math::gain_calculations::CalculateContinuedLoopGain(
            settings_.major_loop_gain, settings_.major_iteration_strategy,
            result, auto_mask_finished_now);
    if (continued_loop_gain != 0.0) {
      if (auto_mask_finished_now) {
        log_receiver_.Info << "Peak was decreased by "
                           << std::round(100.0 * achieved_gain)
                           << "% in this iteration; using major loop gain of "
                           << continued_loop_gain
                           << " to finish this iteration.\n";
        // Because the auto-mask wasn't finished in the previous iteration, the
        // threshold is still set to the auto-mask instead of auto-threshold
        // value.
        parallel_deconvolution_->SetThreshold(final_threshold);
      }
      SetAutoMaskMode(model_set, true);
      const algorithms::ParallelDeconvolutionResult continued_result =
          parallel_deconvolution_->ExecuteMajorIteration(
              residual_set, model_set, psf_images, table_->PsfOffsets(),
              continued_loop_gain);
      result.multiscale_statistics.Merge(
          continued_result.multiscale_statistics);
    }
  }

  residual_set.AssignAndStoreResidual(log_receiver_);
  model_set.InterpolateAndStoreModel(
      parallel_deconvolution_->FirstAlgorithm().Fitter(), log_receiver_);
  multiscale_statistics_->Merge(result.multiscale_statistics);
}

std::unique_ptr<schaapcommon::fitters::SpectralFitter>
Radler::CreateSpectralFitter() const {
  std::vector<double> channel_frequencies;
  std::vector<float> channel_weights;

  if (settings_.spectral_fitting.mode != SpectralFittingMode::kNoFitting) {
    ImageSet::CalculateDeconvolutionFrequencies(*table_, channel_frequencies,
                                                channel_weights);
  }

  return std::make_unique<schaapcommon::fitters::SpectralFitter>(
      settings_.spectral_fitting.mode, settings_.spectral_fitting.terms,
      std::move(channel_frequencies), std::move(channel_weights));
}

void Radler::InitializeDeconvolutionAlgorithm(
    std::unique_ptr<WorkTable> table) {
  auto_mask_is_finished_ = false;
  single_scale_auto_mask_.clear();
  FreeDeconvolutionAlgorithms();
  table_ = std::move(table);
  if (table_->OriginalGroups().empty()) {
    throw std::runtime_error("Nothing to clean");
  }

  if (!std::isfinite(beam_size_)) {
    log_receiver_.Warn << "No proper beam size available in deconvolution!\n";
    beam_size_ = 0.0;
  }

  std::unique_ptr<algorithms::DeconvolutionAlgorithm> algorithm =
      MakeAlgorithm(settings_, beam_size_, pixel_scale_x_, pixel_scale_y_);

  algorithm->SetMaxIterations(settings_.minor_iteration_count);
  algorithm->SetThreshold(settings_.absolute_threshold);
  algorithm->SetMinorLoopGain(settings_.minor_loop_gain);
  algorithm->SetMajorLoopGain(settings_.major_loop_gain);
  algorithm->SetCleanBorderRatio(settings_.border_ratio);
  algorithm->SetDivergenceLimit(settings_.divergence_limit);
  algorithm->SetAllowNegativeComponents(settings_.allow_negative_components);
  algorithm->SetStopOnNegativeComponents(settings_.stop_on_negative_components);
  algorithm->SetUseSubMinorLoopOptimization(
      settings_.use_sub_minor_optimization);
  const size_t n_polarizations = table_->OriginalGroups().front().size();
  algorithm->SetSpectralFitter(CreateSpectralFitter(), n_polarizations);
  algorithm->SetLogReceiver(log_receiver_);

  parallel_deconvolution_->SetAlgorithm(std::move(algorithm));

  if (settings_.spectral_fitting.mode == SpectralFittingMode::kForcedTerms) {
    ReadForcedSpectrumImages();
  }

  ReadMask(*table_);
  ReadScaleMask();
}

void Radler::FreeDeconvolutionAlgorithms() {
  parallel_deconvolution_->FreeDeconvolutionAlgorithms();
  table_.reset();
}

bool Radler::IsInitialized() const {
  return parallel_deconvolution_->IsInitialized();
}

size_t Radler::IterationNumber() const {
  return parallel_deconvolution_->FirstAlgorithm().IterationNumber();
}

void Radler::ReadForcedSpectrumImages() {
  log_receiver_.Debug << "Reading "
                      << settings_.spectral_fitting.forced_filename << ".\n";
  FitsReader reader(settings_.spectral_fitting.forced_filename, false, true);
  if (reader.ImageWidth() != image_width_ ||
      reader.ImageHeight() != image_height_) {
    throw std::runtime_error(
        "The image dimensions of the forced spectrum fits file do not match "
        "the deconvolved image dimensions");
  }
  if (reader.NImages() + 1 != settings_.spectral_fitting.terms) {
    throw std::runtime_error(
        "The number of images in the forced spectrum fits file does not match "
        "the deconvolved image dimensions");
  }
  std::vector<Image> terms(reader.NImages());
  for (size_t spectral_term = 0; spectral_term != reader.NImages();
       ++spectral_term) {
    terms[spectral_term] = Image(image_width_, image_height_);
    reader.ReadIndex(terms[spectral_term].Data(), spectral_term);
  }
  parallel_deconvolution_->SetSpectrallyForcedImages(std::move(terms));
}

void Radler::ReadMask(const WorkTable& group_table) {
  bool has_mask = false;
  if (!settings_.fits_mask.empty()) {
    FitsReader mask_reader(settings_.fits_mask, true, true);
    if (mask_reader.ImageWidth() != image_width_ ||
        mask_reader.ImageHeight() != image_height_) {
      throw std::runtime_error(
          "Specified Fits file mask did not have same dimensions as output "
          "image!");
    }
    aocommon::UVector<float> mask_data(image_width_ * image_height_);
    if (mask_reader.NFrequencies() == 1) {
      log_receiver_.Debug << "Reading mask '" << settings_.fits_mask
                          << "'...\n";
      mask_reader.Read(mask_data.data());
    } else if (mask_reader.NFrequencies() == settings_.channels_out) {
      log_receiver_.Debug << "Reading mask '" << settings_.fits_mask << "' ("
                          << (group_table.Front().mask_channel_index + 1)
                          << ")...\n";
      mask_reader.ReadIndex(mask_data.data(),
                            group_table.Front().mask_channel_index);
    } else {
      std::stringstream msg;
      msg << "The number of frequencies in the specified fits mask ("
          << mask_reader.NFrequencies()
          << ") does not match the number of requested output channels ("
          << settings_.channels_out << ")";
      throw std::runtime_error(msg.str());
    }
    clean_mask_.assign(image_width_ * image_height_, false);
    for (size_t i = 0; i != image_width_ * image_height_; ++i) {
      clean_mask_[i] = (mask_data[i] != 0.0);
    }

    has_mask = true;
  } else if (!settings_.casa_mask.empty()) {
    if (clean_mask_.empty()) {
      log_receiver_.Info << "Reading CASA mask '" << settings_.casa_mask
                         << "'...\n";
      clean_mask_.assign(image_width_ * image_height_, false);
      utils::CasaMaskReader mask_reader(settings_.casa_mask);
      if (mask_reader.Width() != image_width_ ||
          mask_reader.Height() != image_height_) {
        throw std::runtime_error(
            "Specified CASA mask did not have same dimensions as output "
            "image!");
      }
      mask_reader.Read(clean_mask_.data());
    }

    has_mask = true;
  }

  if (settings_.horizon_mask_distance) {
    if (!has_mask) {
      clean_mask_.assign(image_width_ * image_height_, true);
      has_mask = true;
    }

    double fov_sq = M_PI_2 - *settings_.horizon_mask_distance;
    if (fov_sq < 0.0) fov_sq = 0.0;
    if (fov_sq <= M_PI_2) {
      fov_sq = std::sin(fov_sq);
    } else {  // a negative horizon distance was given
      fov_sq = 1.0 - *settings_.horizon_mask_distance;
    }
    fov_sq = fov_sq * fov_sq;
    bool* ptr = clean_mask_.data();

    for (size_t y = 0; y != image_height_; ++y) {
      for (size_t x = 0; x != image_width_; ++x) {
        double l, m;
        ImageCoordinates::XYToLM(x, y, pixel_scale_x_, pixel_scale_y_,
                                 image_width_, image_height_, l, m);
        if (l * l + m * m >= fov_sq) *ptr = false;
        ++ptr;
      }
    }

    log_receiver_.Info << "Saving horizon mask...\n";
    Image image(image_width_, image_height_);
    for (size_t i = 0; i != image_width_ * image_height_; ++i) {
      image[i] = clean_mask_[i] ? 1.0 : 0.0;
    }

    FitsWriter writer;
    writer.SetImageDimensions(image_width_, image_height_,
                              settings_.pixel_scale.x, settings_.pixel_scale.y);
    std::string filename = settings_.horizon_mask_filename;
    if (filename.empty()) {
      filename = settings_.prefix_name + "-horizon-mask.fits";
    }
    writer.Write(filename, image.Data());
  }

  if (has_mask) parallel_deconvolution_->SetCleanMask(clean_mask_.data());
}

std::vector<utils::CompressedMask> Radler::ExtractScaleMasks(
    aocommon::Image& mask) {
  // A float value can represent up to 2^24 integer values exactly, and so it
  // can represent at most 24 scales.
  constexpr size_t kMaxNScales = 24;
  constexpr float kMaxValue = static_cast<float>(size_t{1} << kMaxNScales);
  size_t n_scales = 0;
  for (size_t pix = 0; pix != mask.Size(); ++pix) {
    const float value = mask[pix];
    if (!std::isfinite(value) || value < 0.0f || value >= kMaxValue ||
        value != std::floor(value)) {
      throw std::runtime_error(
          "Invalid value " + std::to_string(value) +
          " in manual scale-dependent mask: values should be integers in the "
          "range [0, 2^24), with the n'th bit selecting the n'th scale");
    }
    n_scales =
        std::max<size_t>(n_scales, std::bit_width(static_cast<size_t>(value)));
  }
  if (n_scales == 0)
    throw std::runtime_error(
        "A manual scale-dependent mask was supplied with not a single set "
        "value");

  std::vector<utils::CompressedMask> result;
  result.reserve(n_scales);
  aocommon::UVector<bool> mask_data(mask.Size());
  for (size_t scale = 0; scale != n_scales; ++scale) {
    for (size_t pix = 0; pix != mask.Size(); ++pix) {
      mask_data[pix] = (static_cast<size_t>(mask[pix]) >> scale) & 1;
    }
    utils::CompressedMask& compressed_mask =
        result.emplace_back(mask.Width(), mask.Height());
    compressed_mask.Set(mask_data.data());
  }
  log_receiver_.Info << "Initialized " << result.size()
                     << " per-scale masks.\n";
  return result;
}

void Radler::ReadScaleMask() {
  if (!settings_.multiscale.scale_mask_filename.empty()) {
    if (settings_.algorithm_type != AlgorithmType::kMultiscale) {
      throw std::runtime_error(
          "A per-scale mask can only be used with multi-scale deconvolution");
    }
    std::ifstream file(settings_.multiscale.scale_mask_filename);
    if (!file.good()) {
      throw std::runtime_error("Failed to open FITS scale mask " +
                               settings_.multiscale.scale_mask_filename);
    }
    FitsReader mask_reader(settings_.multiscale.scale_mask_filename);
    if (mask_reader.ImageWidth() != image_width_ ||
        mask_reader.ImageHeight() != image_height_) {
      throw std::runtime_error("Specified FITS file mask has dimensions of " +
                               std::to_string(mask_reader.ImageWidth()) +
                               " x " +
                               std::to_string(mask_reader.ImageHeight()) +
                               ", which does not match the output image");
    }
    aocommon::Image mask_data(image_width_, image_height_);
    log_receiver_.Debug << "Reading mask '"
                        << settings_.multiscale.scale_mask_filename << "'...\n";
    mask_reader.Read(mask_data.Data());

    parallel_deconvolution_->SetScaleCleanMask(ExtractScaleMasks(mask_data));
  }
}

}  // namespace radler
