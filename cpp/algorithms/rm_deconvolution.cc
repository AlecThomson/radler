#include "rm_deconvolution.h"

#include "rm/rm_operations.h"

#include <utility>

#include <aocommon/units/fluxdensity.h>

#include <schaapcommon/fitters/rmfitter.h>

using aocommon::units::FluxDensity;
using radler::algorithms::rm::CImage;

namespace radler::algorithms {

RmDeconvolution::RmDeconvolution(std::optional<double> auto_threshold,
                                 double beam_size, double pixel_scale_x,
                                 double pixel_scale_y)
    : auto_threshold_(auto_threshold),
      psf_pixel_size_(
          std::ceil(beam_size / std::max(pixel_scale_x, pixel_scale_y))) {}

DeconvolutionResult RmDeconvolution::ExecuteMajorIteration(
    ImageSet& residual_set, ImageSet& model_set,
    const std::vector<aocommon::Image>& psfs) {
  assert(Fitter().GetRmFitter());

  const size_t n_channels = residual_set.NDeconvolutionChannels();
  assert(residual_set.Size() == 2 * n_channels);
  const size_t width = residual_set.Width();
  const size_t height = residual_set.Height();

  const schaapcommon::fitters::RmFitter& rm_fitter = *Fitter().GetRmFitter();
  assert(rm_fitter.GetNChannels() == n_channels);

  LogReceiver().Info << "Transforming residual images to RM space...\n";
  std::vector<CImage> residual_rm =
      rm::TransformImageToRm(rm_fitter, residual_set);
  LogReceiver().Info << "Calculating RM space statistics...\n";
  const auto [mean, stddev] = rm::AbsMeanAndStdDevEstimates(residual_rm);

  const bool* clean_mask = CleanMask();
  rm::Peak peak = rm::FindPeak(residual_rm, clean_mask);
  float abs_peak = std::abs(peak.value);
  DeconvolutionResult result;
  result.starting_peak_value = abs_peak;
  result.final_peak_value = abs_peak;

  const float major_threshold =
      (1.0 - MajorLoopGain()) * (abs_peak - mean) + mean;
  const float full_threshold =
      auto_threshold_ ? (*auto_threshold_ * stddev + mean) : mean;
  const float first_threshold = std::max(full_threshold, major_threshold);
  LogReceiver().Info << "RM noise estimate: "
                     << FluxDensity::ToNiceString(stddev) << ", offset by "
                     << FluxDensity::ToNiceString(mean) << ".\n";
  LogReceiver().Info << "Initial peak: " << FluxDensity::ToNiceString(abs_peak)
                     << ", first threshold: "
                     << FluxDensity::ToNiceString(first_threshold)
                     << ", phi = " << rm_fitter.GetPhi(peak.position.rm)
                     << '\n';
  if (first_threshold <= full_threshold) {
    LogReceiver().Info << "Final stage threshold reached.\n";
  }

  const auto get_stopping_condition = [&]() {
    return abs_peak == 0.0f || abs_peak < first_threshold ||
           IterationNumber() >= MaxIterations();
  };
  if (get_stopping_condition()) return result;

  LogReceiver().Info << "Transforming PSF to RM space...\n";
  const size_t max_psf_size = std::min(width, height);
  const size_t reduced_psf_size =
      std::clamp<size_t>(psf_pixel_size_ * 8, 1, max_psf_size);
  const size_t requested_rm_size =
      rm_fitter.GetNPhi() * rm_psf_kernel_size_ / n_channels;
  const size_t reduced_psf_rm_size =
      std::clamp<size_t>(requested_rm_size, 1, rm_fitter.GetNPhi());
  const size_t rm_psf_start =
      (std::max(rm_fitter.GetNPhi(), reduced_psf_rm_size) -
       reduced_psf_rm_size) /
      2;
  const size_t rm_psf_end =
      std::min(rm_psf_start + reduced_psf_rm_size, rm_fitter.GetNPhi());
  std::vector<CImage> psf_rm =
      rm::PartiallyTransformPsfToRm(rm_fitter, psfs, rm_psf_start, rm_psf_end);
  psf_rm = rm::ShrinkRmCube(psf_rm, reduced_psf_size, psf_rm.size());
  LogReceiver().Info << "PSF size: " << psf_rm.size() << " x "
                     << psf_rm.front().Width() << " x "
                     << psf_rm.front().Height() << '\n';

  std::vector<std::pair<rm::Position, std::complex<float>>> components;
  const auto clean_component = [&]() {
    const std::complex<float> value = peak.value * MinorLoopGain();
    rm::SubtractPsf(residual_rm, psf_rm, peak.position, value);
    components.emplace_back(peak.position, value);
    SetIterationNumber(IterationNumber() + 1);
  };

  while (!get_stopping_condition()) {
    if (UseSubMinorLoopOptimization()) {
      const float sub_minor_gain_threshold =
          (abs_peak - mean) * (1.0f - sub_minor_loop_gain_) + mean;
      const float sub_minor_threshold =
          std::max(first_threshold, sub_minor_gain_threshold);
      const std::vector<rm::Position> peak_list =
          rm::FindPeakList(residual_rm, sub_minor_threshold, clean_mask);
      if (peak_list.empty()) {
        LogReceiver().Warn << "Ending minor loop early because component list "
                              "in subminor loop was empty.\n";
        break;
      }
      const size_t n_pixels = width * height * rm_fitter.GetNPhi();
      const float activated_percentage =
          std::round((peak_list.size() * 1e4f) / n_pixels) * 1e-2f;
      LogReceiver().Debug << "Activated pixels for sub-minor loop: "
                          << peak_list.size() << " (" << activated_percentage
                          << "%)\n";

      const auto get_subminor_stop_condition = [&]() {
        return abs_peak < sub_minor_threshold || get_stopping_condition();
      };

      while (!get_subminor_stop_condition()) {
        clean_component();
        peak = rm::FindMaximumPeakInList(residual_rm, peak_list);
        abs_peak = std::abs(peak.value);
      }
    } else {
      clean_component();
      peak = rm::FindPeak(residual_rm, clean_mask);
      abs_peak = std::abs(peak.value);
    }
    LogReceiver().Info << "Iteration " << IterationNumber()
                       << ", peak = " << FluxDensity::ToNiceString(abs_peak)
                       << ", phi = " << rm_fitter.GetPhi(peak.position.rm)
                       << '\n';
  }

  if (!components.empty()) {
    // Release the RM cubes before allocating the channel model images.
    residual_rm.clear();
    psf_rm.clear();
    ImageSet model_increment = model_set.MakeUnsetCopy();
    model_increment = 0.0f;
    std::vector<float> spectrum(model_increment.Size());
    for (const auto& [position, value] : components) {
      rm_fitter.EvaluateRm(spectrum, position.rm, value);
      for (size_t image = 0; image != spectrum.size(); ++image) {
        model_increment[image][position.pixel] += spectrum[image];
      }
    }
    model_set += model_increment;

    // Use the full channel PSFs and pad for linear convolution at the edges.
    constexpr double kConvolutionPadding = 1.2;
    rm::ConvolveAndSubtractModel(residual_set, model_increment, psfs,
                                 kConvolutionPadding);
  }

  result.final_peak_value = abs_peak;
  result.is_diverging = false;
  result.another_iteration_required = abs_peak > full_threshold;
  return result;
}

}  // namespace radler::algorithms
