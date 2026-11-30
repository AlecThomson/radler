// SPDX-License-Identifier: LGPL-3.0-only

#include "component_list.h"

#include <algorithm>
#include <utility>
#include <vector>

#include <aocommon/imagecoordinates.h>
#include <aocommon/uvector.h>

#include "algorithms/multiscale_algorithm.h"
#include "radler.h"
#include "utils/write_model.h"

using aocommon::ImageCoordinates;

namespace radler {
void ComponentList::WriteSources(
    const Radler& radler, const std::string& filename,
    long double pixel_scale_x, long double pixel_scale_y,
    long double phase_centre_ra, long double phase_centre_dec,
    long double l_shift, long double m_shift) const {
  const algorithms::DeconvolutionAlgorithm& deconvolution_algorithm =
      radler.MaxScaleCountAlgorithm();
  if (const auto* multiscale_algorithm =
          dynamic_cast<const algorithms::MultiScaleAlgorithm*>(
              &deconvolution_algorithm)) {
    Write(filename, *multiscale_algorithm, pixel_scale_x, pixel_scale_y,
          phase_centre_ra, phase_centre_dec, l_shift, m_shift);
  } else {
    WriteSingleScale(filename, deconvolution_algorithm, pixel_scale_x,
                     pixel_scale_y, phase_centre_ra, phase_centre_dec, l_shift,
                     m_shift);
  }
}

void ComponentList::Write(const std::string& filename,
                          const algorithms::MultiScaleAlgorithm& multiscale,
                          long double pixel_scale_x, long double pixel_scale_y,
                          long double phase_centre_ra,
                          long double phase_centre_dec, long double l_shift,
                          long double m_shift) const {
  aocommon::UVector<double> scale_sizes(NScales());
  for (size_t scale_index = 0; scale_index != NScales(); ++scale_index) {
    scale_sizes[scale_index] = multiscale.ScaleSize(scale_index);
  }
  Write(filename, multiscale.Fitter(), scale_sizes, pixel_scale_x,
        pixel_scale_y, phase_centre_ra, phase_centre_dec, l_shift, m_shift);
}

void ComponentList::WriteSingleScale(
    const std::string& filename,
    const algorithms::DeconvolutionAlgorithm& algorithm,
    long double pixel_scale_x, long double pixel_scale_y,
    long double phase_centre_ra, long double phase_centre_dec,
    long double l_shift, long double m_shift) const {
  aocommon::UVector<double> scale_sizes(1, 0);
  Write(filename, algorithm.Fitter(), scale_sizes, pixel_scale_x, pixel_scale_y,
        phase_centre_ra, phase_centre_dec, l_shift, m_shift);
}

void ComponentList::Write(const std::string& filename,
                          const schaapcommon::fitters::SpectralFitter& fitter,
                          const aocommon::UVector<double>& scale_sizes,
                          long double pixel_scale_x, long double pixel_scale_y,
                          long double phase_centre_ra,
                          long double phase_centre_dec, long double l_shift,
                          long double m_shift) const {
  if (components_added_since_last_merge_ != 0) {
    throw std::runtime_error(
        "ComponentList::Write called while there are yet unmerged components. "
        "Run ComponentList::MergeDuplicates() first.");
  }

  if (fitter.Mode() == schaapcommon::fitters::SpectralFittingMode::kNoFitting &&
      n_frequencies_ > 1) {
    throw std::runtime_error(
        "Can't Write component list, because you have not specified a spectral "
        "fitting method. You probably want to add '-fit-spectral-pol'.");
  }

  std::ofstream file(filename);
  bool use_log_si = false;
  switch (fitter.Mode()) {
    case schaapcommon::fitters::SpectralFittingMode::kNoFitting:
    case schaapcommon::fitters::SpectralFittingMode::kPolynomial:
    case schaapcommon::fitters::SpectralFittingMode::kRotationMeasure:
      use_log_si = false;
      break;
    case schaapcommon::fitters::SpectralFittingMode::kForcedTerms:
    case schaapcommon::fitters::SpectralFittingMode::kLogPolynomial:
      use_log_si = true;
      break;
  }
  utils::WriteHeaderForSpectralTerms(file, fitter.ReferenceFrequency());
  std::vector<float> terms;
  for (size_t scale_index = 0; scale_index != NScales(); ++scale_index) {
    const ScaleList& list = list_per_scale_[scale_index];
    size_t component_index = 0;
    const double scale = scale_sizes[scale_index];
    // Using the FWHM formula for a Gaussian
    const double
        fwhm =
            2.0L * sqrtl(2.0L * logl(2.0L)) *
            algorithms::multiscale::MultiScaleTransforms::GaussianSigma(scale),
        scale_fwhml = fwhm * pixel_scale_x * (180.0 * 60.0 * 60.0 / M_PI),
        scale_fwhmm = fwhm * pixel_scale_y * (180.0 * 60.0 * 60.0 / M_PI);
    size_t value_index = 0;
    for (size_t index = 0; index != list.positions.size(); ++index) {
      const size_t x = list.positions[index].x;
      const size_t y = list.positions[index].y;
      aocommon::UVector<float> spectrum(n_frequencies_);
      for (size_t frequency = 0; frequency != n_frequencies_; ++frequency) {
        spectrum[frequency] = list.values[value_index];
        ++value_index;
      }
      if (n_frequencies_ == 1) {
        terms.assign(1, spectrum[0]);
      } else {
        fitter.Fit(terms, spectrum.data(), x, y);
      }
      long double l, m;
      ImageCoordinates::XYToLM<long double>(x, y, pixel_scale_x, pixel_scale_y,
                                            width_, height_, l, m);
      l += l_shift;
      m += m_shift;
      long double ra, dec;
      ImageCoordinates::LMToRaDec(l, m, phase_centre_ra, phase_centre_dec, ra,
                                  dec);
      std::ostringstream name;
      name << 's' << scale_index << 'c' << component_index;
      if (scale == 0.0) {
        radler::utils::WritePolynomialPointComponent(
            file, name.str(), ra, dec, use_log_si, terms,
            fitter.ReferenceFrequency());
      } else {
        radler::utils::WritePolynomialGaussianComponent(
            file, name.str(), ra, dec, use_log_si, terms,
            fitter.ReferenceFrequency(), scale_fwhml, scale_fwhmm, 0.0);
      }
      ++component_index;
    }
  }
}

ComponentList ComponentList::ExtractPolarization(
    size_t polarization_index, size_t n_polarizations) const {
  if (n_polarizations == 0 || n_frequencies_ % n_polarizations != 0 ||
      polarization_index >= n_polarizations) {
    throw std::runtime_error(
        "ComponentList::ExtractPolarization: invalid polarization index or "
        "count");
  }
  const size_t n_channels = n_frequencies_ / n_polarizations;
  ComponentList result(width_, height_, NScales(), n_channels);
  // Copying preserves the merge state: unmerged components stay unmerged.
  result.components_added_since_last_merge_ =
      components_added_since_last_merge_;
  for (size_t scale_index = 0; scale_index != NScales(); ++scale_index) {
    const ScaleList& source = list_per_scale_[scale_index];
    ScaleList& destination = result.list_per_scale_[scale_index];
    destination.positions = source.positions;
    const size_t n_components = source.positions.size();
    destination.values.resize(n_components * n_channels);
    for (size_t component = 0; component != n_components; ++component) {
      const float* source_values = &source.values[component * n_frequencies_];
      float* destination_values = &destination.values[component * n_channels];
      // Pick every n_polarizations-th value, starting at polarization_index.
      for (size_t channel = 0; channel != n_channels; ++channel) {
        destination_values[channel] =
            source_values[channel * n_polarizations + polarization_index];
      }
    }
  }
  return result;
}

void ComponentList::LoadFromImageSet(ImageSet& image_set, size_t scale_index) {
  components_added_since_last_merge_ = 0;
  list_per_scale_[scale_index].positions.clear();
  list_per_scale_[scale_index].values.clear();
  for (size_t y = 0; y != height_; ++y) {
    const size_t row_index = y * width_;
    for (size_t x = 0; x != width_; ++x) {
      const size_t pos_index = row_index + x;
      bool is_non_zero = false;
      for (size_t image_index = 0; image_index != image_set.Size();
           ++image_index) {
        if (image_set[image_index][pos_index] != 0.0) {
          is_non_zero = true;
          break;
        }
      }
      if (is_non_zero) {
        list_per_scale_[scale_index].positions.emplace_back(x, y);
        for (size_t image_index = 0; image_index != image_set.Size();
             ++image_index) {
          list_per_scale_[scale_index].values.push_back(
              image_set[image_index][pos_index]);
        }
      }
    }
  }
}

void ComponentList::MergeDuplicates(size_t scale_index) {
  // Components at the same pixel are merged by adding their values in list
  // order. The merged components are ordered by their first frequency with a
  // non zero value, then by pixel. Components with only zero values are
  // removed.
  ScaleList& list = list_per_scale_[scale_index];
  const size_t n_components = list.positions.size();

  // Pairs of pixel and list index, sorted by pixel and then by list index.
  std::vector<std::pair<size_t, size_t>> order(n_components);
  for (size_t index = 0; index != n_components; ++index) {
    const Position& position = list.positions[index];
    order[index] = {position.x + position.y * width_, index};
  }
  std::sort(order.begin(), order.end());

  std::vector<size_t> pixels;
  // n_frequencies_ sums per pixel. Reserved, because UVector::resize(n, value)
  // allocates exactly n, which would make merging quadratic.
  aocommon::UVector<float> sums;
  sums.reserve(n_components * n_frequencies_);
  // The first frequency with a non zero sum per pixel, n_frequencies_ if none.
  std::vector<size_t> first_non_zero;
  for (size_t i = 0; i != n_components;) {
    const size_t pixel = order[i].first;
    pixels.push_back(pixel);
    sums.resize(sums.size() + n_frequencies_, 0.0f);
    float* sum = &sums[sums.size() - n_frequencies_];
    for (; i != n_components && order[i].first == pixel; ++i) {
      const float* values = &list.values[order[i].second * n_frequencies_];
      for (size_t frequency = 0; frequency != n_frequencies_; ++frequency) {
        sum[frequency] += values[frequency];
      }
    }
    size_t frequency = 0;
    while (frequency != n_frequencies_ && sum[frequency] == 0.0f) ++frequency;
    first_non_zero.push_back(frequency);
  }

  aocommon::UVector<float> new_values;
  aocommon::UVector<Position> new_positions;
  for (size_t frequency = 0; frequency != n_frequencies_; ++frequency) {
    for (size_t index = 0; index != pixels.size(); ++index) {
      if (first_non_zero[index] == frequency) {
        const float* sum = &sums[index * n_frequencies_];
        new_values.insert(new_values.end(), sum, sum + n_frequencies_);
        new_positions.emplace_back(pixels[index] % width_,
                                   pixels[index] / width_);
      }
    }
  }
  std::swap(list.values, new_values);
  std::swap(list.positions, new_positions);
}

}  // namespace radler
