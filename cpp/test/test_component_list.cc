// SPDX-License-Identifier: LGPL-3.0-only

#include <array>
#include <cmath>
#include <limits>

#include <boost/test/unit_test.hpp>

#include "component_list.h"

namespace radler {

BOOST_AUTO_TEST_SUITE(component_list)

struct ComponentListFixture {
  ComponentListFixture() : list(512, 512, 4, 3) {
    aocommon::UVector<float> values = {1.0, 2.0, 3.0};
    list.Add(256, 256, 1, values.data());
    values = {5.0, 6.0, 7.0};
    list.Add(256, 256, 1, values.data());
    values = {8.0, 9.0, 10.0};
    list.Add(511, 511, 0, values.data());
    values = {11.0, 12.0, 13.0};
    list.Add(13, 42, 3, values.data());

    list.MergeDuplicates();
  }

  ComponentList list;
  aocommon::UVector<float> values;
};

BOOST_FIXTURE_TEST_CASE(adding_values, ComponentListFixture) {
  BOOST_CHECK_EQUAL(list.ComponentCount(0), 1u);
  BOOST_CHECK_EQUAL(list.ComponentCount(1), 1u);
  BOOST_CHECK_EQUAL(list.ComponentCount(2), 0u);
  BOOST_CHECK_EQUAL(list.ComponentCount(3), 1u);

  size_t x;
  size_t y;
  aocommon::UVector<float> values(3);

  list.GetComponent(0, 0, x, y, values.data());
  BOOST_CHECK_EQUAL(x, 511u);
  BOOST_CHECK_EQUAL(y, 511u);
  BOOST_CHECK_CLOSE_FRACTION(values[0], 8.0, 1e-5);
  BOOST_CHECK_CLOSE_FRACTION(values[1], 9.0, 1e-5);
  BOOST_CHECK_CLOSE_FRACTION(values[2], 10.0, 1e-5);

  list.GetComponent(1, 0, x, y, values.data());
  BOOST_CHECK_EQUAL(x, 256u);
  BOOST_CHECK_EQUAL(y, 256u);
  BOOST_CHECK_CLOSE_FRACTION(values[0], 6.0, 1e-5);
  BOOST_CHECK_CLOSE_FRACTION(values[1], 8.0, 1e-5);
  BOOST_CHECK_CLOSE_FRACTION(values[2], 10.0, 1e-5);

  list.GetComponent(3, 0, x, y, values.data());
  BOOST_CHECK_EQUAL(x, 13u);
  BOOST_CHECK_EQUAL(y, 42u);
  BOOST_CHECK_CLOSE_FRACTION(values[0], 11.0, 1e-5);
  BOOST_CHECK_CLOSE_FRACTION(values[1], 12.0, 1e-5);
  BOOST_CHECK_CLOSE_FRACTION(values[2], 13.0, 1e-5);
}

BOOST_FIXTURE_TEST_CASE(get_position, ComponentListFixture) {
  BOOST_CHECK_EQUAL(list.GetPositions(0).size(), 1u);
  BOOST_CHECK_EQUAL(list.GetPositions(1).size(), 1u);
  BOOST_CHECK_EQUAL(list.GetPositions(2).size(), 0u);
  BOOST_CHECK_EQUAL(list.GetPositions(3).size(), 1u);

  BOOST_CHECK_EQUAL(list.GetPositions(0)[0].x, 511u);
  BOOST_CHECK_EQUAL(list.GetPositions(0)[0].y, 511u);

  BOOST_CHECK_EQUAL(list.GetPositions(1)[0].x, 256u);
  BOOST_CHECK_EQUAL(list.GetPositions(1)[0].y, 256u);

  BOOST_CHECK_EQUAL(list.GetPositions(3)[0].x, 13u);
  BOOST_CHECK_EQUAL(list.GetPositions(3)[0].y, 42u);
}

BOOST_FIXTURE_TEST_CASE(multiply_scale_component, ComponentListFixture) {
  for (size_t i = 0; i != list.NScales(); ++i) {
    // Second scale is empty (captured in DEBUG mode via an assert)
    if (i != 2u) {
      for (size_t j = 0; j != list.NFrequencies(); ++j) {
        list.MultiplyScaleComponent(i, 0, j, static_cast<double>(j + 1u));
      }
    }
  }

  size_t x;
  size_t y;
  aocommon::UVector<float> values(3);

  list.GetComponent(0, 0, x, y, values.data());
  BOOST_CHECK_CLOSE_FRACTION(values[0], 8.0, 1e-5);
  BOOST_CHECK_CLOSE_FRACTION(values[1], 18.0, 1e-5);
  BOOST_CHECK_CLOSE_FRACTION(values[2], 30.0, 1e-5);

  list.GetComponent(1, 0, x, y, values.data());
  BOOST_CHECK_CLOSE_FRACTION(values[0], 6.0, 1e-5);
  BOOST_CHECK_CLOSE_FRACTION(values[1], 16.0, 1e-5);
  BOOST_CHECK_CLOSE_FRACTION(values[2], 30.0, 1e-5);

  list.GetComponent(3, 0, x, y, values.data());
  BOOST_CHECK_CLOSE_FRACTION(values[0], 11.0, 1e-5);
  BOOST_CHECK_CLOSE_FRACTION(values[1], 24.0, 1e-5);
  BOOST_CHECK_CLOSE_FRACTION(values[2], 39.0, 1e-5);
}

BOOST_AUTO_TEST_CASE(merge_duplicates) {
  ComponentList list(4, 4, 1, 2);
  aocommon::UVector<float> values = {0.0, 1.0};
  list.Add(1, 0, 0, values.data());
  values = {2.0, 2.0};
  list.Add(3, 2, 0, values.data());
  values = {1.0, 3.0};
  list.Add(0, 1, 0, values.data());
  values = {-1.0, -3.0};
  list.Add(0, 1, 0, values.data());
  values = {4.0, 0.0};
  list.Add(2, 0, 0, values.data());
  values = {1.0, 1.0};
  list.Add(3, 2, 0, values.data());

  list.MergeDuplicates();

  // The component at (0, 1) adds up to zero and is removed. The others are
  // ordered by their first non-zero frequency, then by pixel.
  BOOST_REQUIRE_EQUAL(list.ComponentCount(0), 3u);
  const std::array<std::array<size_t, 2>, 3> expected_positions = {
      {{2, 0}, {3, 2}, {1, 0}}};
  const std::array<std::array<float, 2>, 3> expected_values = {
      {{4.0, 0.0}, {3.0, 3.0}, {0.0, 1.0}}};
  for (size_t i = 0; i != 3; ++i) {
    size_t x;
    size_t y;
    list.GetComponent(0, i, x, y, values.data());
    BOOST_CHECK_EQUAL(x, expected_positions[i][0]);
    BOOST_CHECK_EQUAL(y, expected_positions[i][1]);
    BOOST_CHECK_EQUAL(values[0], expected_values[i][0]);
    BOOST_CHECK_EQUAL(values[1], expected_values[i][1]);
  }
}

BOOST_AUTO_TEST_CASE(merge_duplicates_edge_values) {
  ComponentList list(4, 4, 1, 2);
  // Only adding these in list order gives 1, the other orders give 0 or -1e20.
  aocommon::UVector<float> values = {1e20f, -0.0f};
  list.Add(1, 1, 0, values.data());
  values = {-1e20f, -0.0f};
  list.Add(1, 1, 0, values.data());
  values = {1.0f, -0.0f};
  list.Add(1, 1, 0, values.data());
  values = {-0.0f, -0.0f};
  list.Add(2, 2, 0, values.data());
  values = {0.0f, std::numeric_limits<float>::quiet_NaN()};
  list.Add(3, 3, 0, values.data());

  list.MergeDuplicates();

  // Negative zeros add up to positive zeros, so the component at (2, 2) is
  // removed. A NaN counts as non zero.
  BOOST_REQUIRE_EQUAL(list.ComponentCount(0), 2u);
  size_t x;
  size_t y;
  list.GetComponent(0, 0, x, y, values.data());
  BOOST_CHECK_EQUAL(x, 1u);
  BOOST_CHECK_EQUAL(y, 1u);
  BOOST_CHECK_EQUAL(values[0], 1.0f);
  BOOST_CHECK_EQUAL(values[1], 0.0f);
  BOOST_CHECK(!std::signbit(values[1]));
  list.GetComponent(0, 1, x, y, values.data());
  BOOST_CHECK_EQUAL(x, 3u);
  BOOST_CHECK_EQUAL(y, 3u);
  BOOST_CHECK_EQUAL(values[0], 0.0f);
  BOOST_CHECK(std::isnan(values[1]));
}

BOOST_AUTO_TEST_CASE(extract_polarization) {
  // 2 channels x 3 polarizations, stored channel-major: [c0p0 c0p1 c0p2 c1p0
  // c1p1 c1p2], as in an ImageSet.
  constexpr size_t kNPolarizations = 3;
  ComponentList list(10, 10, 2, 2 * kNPolarizations);
  std::vector<float> values = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  list.Add(1, 2, 0, values.data());
  values = {-1.0f, -2.0f, -3.0f, -4.0f, -5.0f, -6.0f};
  list.Add(3, 4, 1, values.data());
  list.MergeDuplicates();

  for (size_t p = 0; p != kNPolarizations; ++p) {
    const ComponentList extracted = list.ExtractPolarization(p, kNPolarizations);
    BOOST_CHECK_EQUAL(extracted.NFrequencies(), 2u);
    BOOST_CHECK_EQUAL(extracted.NScales(), 2u);
    BOOST_CHECK_EQUAL(extracted.Width(), 10u);
    BOOST_CHECK_EQUAL(extracted.Height(), 10u);
    BOOST_REQUIRE_EQUAL(extracted.ComponentCount(0), 1u);
    BOOST_REQUIRE_EQUAL(extracted.ComponentCount(1), 1u);

    size_t x;
    size_t y;
    std::vector<float> result(2);
    extracted.GetComponent(0, 0, x, y, result.data());
    BOOST_CHECK_EQUAL(x, 1u);
    BOOST_CHECK_EQUAL(y, 2u);
    BOOST_CHECK_EQUAL(result[0], float(1 + p));
    BOOST_CHECK_EQUAL(result[1], float(4 + p));

    extracted.GetComponent(1, 0, x, y, result.data());
    BOOST_CHECK_EQUAL(x, 3u);
    BOOST_CHECK_EQUAL(y, 4u);
    BOOST_CHECK_EQUAL(result[0], -float(1 + p));
    BOOST_CHECK_EQUAL(result[1], -float(4 + p));
  }

  BOOST_CHECK_THROW(list.ExtractPolarization(3, kNPolarizations),
                    std::runtime_error);
  BOOST_CHECK_THROW(list.ExtractPolarization(0, 4), std::runtime_error);
  BOOST_CHECK_THROW(list.ExtractPolarization(0, 0), std::runtime_error);
}

BOOST_AUTO_TEST_SUITE_END()

}  // namespace radler
