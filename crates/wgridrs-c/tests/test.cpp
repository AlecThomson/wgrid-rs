// Checks the C++ interface against the measurement equation.

#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstdio>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "wgridrs.hpp"

namespace {

int failures = 0;

void check(bool passed, const std::string &name) {
  if (!passed) {
    std::fprintf(stderr, "failed: %s\n", name.c_str());
    ++failures;
  }
}

// Coordinates, weights and mask of visibilities whose rows differ in their channels.
struct Observation {
  std::vector<double> uvw;
  std::vector<double> frequencies{1.0e8, 1.1e8, 1.4e8, 1.2e8, 0.9e8};
  std::vector<std::size_t> band_sizes{3, 2};
  std::vector<std::size_t> band_of_row;
  // Frequency and row of each visibility.
  std::vector<std::pair<double, std::size_t>> visibilities;
  std::unique_ptr<bool[]> mask;

  Observation() {
    std::mt19937 random(1);
    std::uniform_real_distribution<double> coordinate(-50.0, 50.0);
    for (std::size_t row = 0; row < 40; ++row) {
      for (int axis = 0; axis < 3; ++axis) uvw.push_back(coordinate(random));
      band_of_row.push_back(row % 3 == 0);
      const std::size_t first = band_of_row[row] == 0 ? 0 : band_sizes[0];
      for (std::size_t channel = 0; channel < band_sizes[band_of_row[row]]; ++channel) {
        visibilities.emplace_back(frequencies[first + channel], row);
      }
    }
    mask = std::make_unique<bool[]>(visibilities.size());
    for (std::size_t i = 0; i < visibilities.size(); ++i) mask[i] = i % 7 != 0;
  }

  // Every member differs from its default and from the others.
  wgridrs::Problem problem() const {
    wgridrs::Problem problem;
    problem.uvw = uvw.data();
    problem.rows = band_of_row.size();
    problem.frequencies = frequencies.data();
    problem.channels = frequencies.size();
    problem.band_of_row = band_of_row.data();
    problem.band_sizes = band_sizes.data();
    problem.bands = band_sizes.size();
    problem.mask = mask.get();
    problem.flip[1] = true;
    problem.size[0] = 24;
    problem.size[1] = 36;
    problem.pixel_size[0] = 0.02;
    problem.pixel_size[1] = 0.01;
    problem.centre[0] = 0.1;
    problem.centre[1] = -0.2;
    problem.oversampling[0] = 1.5;
    problem.oversampling[1] = 2.0;
    problem.threads = 2;
    return problem;
  }

  // Calls f(pixel, visibility, phasor), with the phasor divided by n if requested, for all pairs
  // with a visibility that is used.
  template <typename F>
  void for_each(const wgridrs_problem &problem, F f) const {
    for (std::size_t pixel = 0; pixel < problem.size[0] * problem.size[1]; ++pixel) {
      const std::array<std::size_t, 2> index{pixel / problem.size[1], pixel % problem.size[1]};
      std::array<double, 2> direction;
      for (int axis = 0; axis < 2; ++axis) {
        const double offset = double(index[axis]) - double(problem.size[axis] / 2);
        direction[axis] = problem.centre[axis] + offset * problem.pixel_size[axis];
      }
      const auto [l, m] = direction;
      const double n = std::sqrt(1 - l * l - m * m);
      for (std::size_t i = 0; i < visibilities.size(); ++i) {
        if (!mask[i]) continue;
        const auto [frequency, row] = visibilities[i];
        const double turns = frequency / 299792458.0 *
                             (uvw[3 * row] * l - uvw[3 * row + 1] * m - uvw[3 * row + 2] * (n - 1));
        f(pixel, i, std::polar(problem.divide_by_n ? 1 / n : 1, 2 * std::acos(-1.0) * turns));
      }
    }
  }
};

template <typename T>
double error(const std::vector<T> &actual, const std::vector<T> &expected) {
  double difference = 0;
  double norm = 0;
  for (std::size_t i = 0; i < expected.size(); ++i) {
    difference += std::norm(std::complex<double>(actual[i] - expected[i]));
    norm += std::norm(std::complex<double>(expected[i]));
  }
  return std::sqrt(difference / norm);
}

template <typename T>
void test_results(const Observation &observation, double epsilon, bool divide_by_n,
                  const std::string &name) {
  std::mt19937 random(2);
  std::uniform_real_distribution<T> value(-1, 1);
  wgridrs::Problem problem = observation.problem();
  problem.epsilon = epsilon;
  problem.divide_by_n = divide_by_n;
  const std::size_t pixels = problem.size[0] * problem.size[1];
  const std::size_t count = observation.visibilities.size();

  std::vector<T> weights(count);
  for (T &weight : weights) weight = 2 + value(random);
  std::vector<std::complex<T>> visibilities(count);
  for (auto &visibility : visibilities) visibility = {value(random), value(random)};
  std::vector<T> image(pixels);
  for (T &pixel : image) pixel = value(random);

  std::vector<double> exact_image(pixels);
  const std::complex<T> untouched(7, 8);
  std::vector<std::complex<double>> exact_visibilities(count);
  observation.for_each(problem, [&](std::size_t pixel, std::size_t i, std::complex<double> phasor) {
    const std::complex<double> factor = phasor * double(weights[i]);
    exact_image[pixel] += (std::complex<double>(visibilities[i]) * factor).real();
    exact_visibilities[i] += double(image[pixel]) * std::conj(factor);
  });
  const std::vector<T> expected_image(exact_image.begin(), exact_image.end());
  std::vector<std::complex<T>> expected_visibilities;
  for (std::size_t i = 0; i < count; ++i) {
    expected_visibilities.push_back(observation.mask[i] ? std::complex<T>(exact_visibilities[i])
                                                        : untouched);
  }

  const auto plan = wgridrs::plan<T>(problem, weights.data());
  std::vector<T> gridded(pixels, T(5));
  wgridrs::grid(plan, visibilities.data(), gridded.data());
  check(error(gridded, expected_image) < epsilon, name + " gridding");

  std::atomic<std::size_t> calls{0};
  std::vector<T> gridded_from(pixels, T(5));
  wgridrs::grid_from(
      plan,
      [&](std::size_t i) {
        ++calls;
        return visibilities[i];
      },
      gridded_from.data());
  check(error(gridded_from, expected_image) < epsilon, name + " gridding from a function");
  std::size_t used = 0;
  for (std::size_t i = 0; i < count; ++i) used += observation.mask[i];
  check(calls == used, name + " number of calls");

  std::vector<std::complex<T>> degridded(count, untouched);
  wgridrs::degrid(plan, image.data(), degridded.data());
  check(error(degridded, expected_visibilities) < epsilon, name + " degridding");
  bool unchanged = true;
  for (std::size_t i = 0; i < count; ++i) {
    unchanged &= observation.mask[i] || degridded[i] == untouched;
  }
  check(unchanged, name + " unused visibilities");
}

void test_errors(const Observation &observation) {
  wgridrs::Problem problem = observation.problem();
  problem.size[0] = 23;
  std::string message;
  try {
    wgridrs::plan<float>(problem);
  } catch (const std::invalid_argument &error) {
    message = error.what();
  }
  check(message.find("23") != std::string::npos, "message for an odd image size");

  const auto plan = wgridrs::plan<float>(observation.problem());
  std::vector<float> image(problem.size[0] * problem.size[1] + problem.size[1]);
  message.clear();
  try {
    wgridrs::grid_from(
        plan,
        [](std::size_t) -> std::complex<float> { throw std::runtime_error("from the callback"); },
        image.data());
  } catch (const std::runtime_error &error) {
    message = error.what();
  }
  check(message == "from the callback", "exception in a callback");
}

}  // namespace

int main() {
  const Observation observation;
  test_results<float>(observation, 1e-4, true, "single");
  test_results<double>(observation, 1e-9, false, "double");
  test_errors(observation);
  return failures == 0 ? 0 : 1;
}
