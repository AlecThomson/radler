// SPDX-License-Identifier: LGPL-3.0-only

#ifndef RADLER_ALGORITHMS_PARALLEL_DECONVOLUTION_H_
#define RADLER_ALGORITHMS_PARALLEL_DECONVOLUTION_H_

#include <memory>
#include <mutex>
#include <shared_mutex>
#include <vector>

#include <aocommon/image.h>
#include <aocommon/logger.h>
#include <aocommon/uvector.h>

#include "component_list.h"
#include "image_set.h"
#include "settings.h"
#include "algorithms/deconvolution_algorithm.h"
#include "logging/subimage_logset.h"
#include "utils/compressed_mask.h"

namespace radler::algorithms {

struct SubImage {
  size_t index;
  size_t x;
  size_t y;
  size_t width;
  size_t height;
  // Mask to be used during deconvoution (combines user mask with the
  // boundary mask)
  aocommon::UVector<bool> mask;
  // Selects the pixels inside this subimage
  aocommon::UVector<bool> boundary_mask;
  double peak;
  bool reached_major_threshold;
  MultiscaleStatistics multiscale_statistics;
};

// Locks shared by the sub-image threads in ExecuteParallelRun().
struct ParallelLocks {
  // Guards the residual (data) image. Trim() takes a shared lock, so all
  // sub-images can trim concurrently at the start of a pass. CopyMasked()
  // takes an exclusive lock: although boundary masks partition the image, a
  // Trim() reads the full bounding box of a sub-image, which overlaps the
  // boundary masks of its neighbours.
  std::shared_mutex data_mutex;
  // Guards the result model. AddSubImage() adds the full bounding box of a
  // sub-image, and bounding boxes of neighbouring sub-images overlap.
  std::mutex model_mutex;
  // Guards scale_masks_ and component_list_.
  std::mutex scale_masks_mutex;
};

struct ParallelDeconvolutionResult {
  bool another_iteration_required;
  aocommon::OptionalNumber<float> start_peak;
  aocommon::OptionalNumber<float> end_peak;
  MultiscaleStatistics multiscale_statistics;
};

class ParallelDeconvolution {
 public:
  ParallelDeconvolution(const Settings& settings, aocommon::LogReceiver& log);

  ~ParallelDeconvolution();

  ParallelDeconvolution(const ParallelDeconvolution&) = delete;
  ParallelDeconvolution(ParallelDeconvolution&&) = delete;

  DeconvolutionAlgorithm& FirstAlgorithm() { return *algorithms_.front(); }
  const DeconvolutionAlgorithm& FirstAlgorithm() const {
    return *algorithms_.front();
  }

  ComponentList GetComponentList(const WorkTable& table) const;

  /**
   * @brief Same as @c FirstAlgorithm , except that for a multi-scale clean
   * the algorithm with the maximum number of scale counts is returned.
   */
  const DeconvolutionAlgorithm& MaxScaleCountAlgorithm() const;

  void SetAlgorithm(std::unique_ptr<DeconvolutionAlgorithm> algorithm);

  void SetRmsFactorImage(aocommon::Image&& image);

  void SetThreshold(double threshold);

  void SetMinorLoopGain(double gain);

  bool IsInitialized() const { return !algorithms_.empty(); }

  /**
   * Set the multiscale auto-masking mode. This method requires that the class
   * is initialized with the multiscale algorithm.
   */
  void SetMultiscaleAutoMaskMode(bool track_per_scale_masks,
                                 bool use_per_scale_masks);

  void SetComponentOptimization(OptimizationAlgorithm algorithm);

  void SetCleanMask(const bool* mask);

  void SetSpectrallyForcedImages(std::vector<aocommon::Image>&& images);

  /** @param psf_images @see @ref ImageSet::LoadAndAveragePsfs. */
  ParallelDeconvolutionResult ExecuteMajorIteration(
      ImageSet& data_image, ImageSet& model_image,
      const std::vector<std::vector<aocommon::Image>>& psf_images,
      const std::vector<PsfOffset>& psf_offsets, double major_loop_gain);

  void FreeDeconvolutionAlgorithms() {
    algorithms_.clear();
    mask_ = nullptr;
    user_scale_masks_.clear();
  }

  /**
   * Set user-provided per-scale clean masks, one per scale and each of the
   * full image size. This method requires that the class is initialized with
   * the multiscale algorithm. The masks are intersected with the clean mask,
   * which must therefore be set first. Like the clean mask, these masks are
   * used until the auto-mask takes over.
   */
  void SetScaleCleanMask(std::vector<utils::CompressedMask>&& scale_masks);

 private:
  /** @param psf_images @see @ref ImageSet::LoadAndAveragePsfs. */
  ParallelDeconvolutionResult ExecuteParallelRun(
      ImageSet& data_image, ImageSet& model_image,
      const std::vector<std::vector<aocommon::Image>>& psf_images,
      const std::vector<PsfOffset>& psf_offsets, double major_loop_gain);

  ParallelDeconvolutionResult ExecuteSingleThreadedRun(
      ImageSet& data_image, ImageSet& model_image,
      const std::vector<std::vector<aocommon::Image>>& psf_images,
      const std::vector<PsfOffset>& psf_offsets, double major_loop_gain);

  /** @param psf_images @see @ref ImageSet::LoadAndAveragePsfs. */
  void RunSubImage(SubImage& sub_image, ImageSet& data_image,
                   const ImageSet& model_image, ImageSet& result_model,
                   const std::vector<aocommon::Image>& psf_images,
                   double major_iteration_threshold, bool find_peak_only,
                   ParallelLocks& locks);

  std::vector<std::unique_ptr<DeconvolutionAlgorithm>> algorithms_;
  logging::SubImageLogSet sub_image_logs_;
  // Radler::settings_ outlives ParallelDeconvolution::settings_
  const Settings& settings_;
  const bool* mask_;
  std::vector<aocommon::Image> spectrally_forced_images_;
  bool track_per_scale_masks_;
  bool use_per_scale_masks_;
  // Per-scale masks tracked by the auto-mask.
  std::vector<utils::CompressedMask> scale_masks_;
  // Per-scale masks provided by the user.
  std::vector<utils::CompressedMask> user_scale_masks_;
  std::unique_ptr<class ComponentList> component_list_;
  aocommon::Image rms_image_;
  aocommon::LogReceiver* log_;
};
}  // namespace radler::algorithms
#endif
