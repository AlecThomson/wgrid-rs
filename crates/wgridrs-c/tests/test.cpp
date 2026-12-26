// Checks the C++ interface against the measurement equation.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstdio>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if __cplusplus >= 202002L
#include <span>
#endif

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
  wgridrs::Image geometry{{24, 36}, {0.02, 0.01}, {0.1, -0.2}};
  std::vector<double> uvw;
  std::vector<double> frequencies{1.0e8, 1.1e8, 1.4e8, 1.2e8, 0.9e8};
  std::vector<std::size_t> band_sizes{3, 2};
  std::vector<std::size_t> band_of_row;
  // Frequency and row of each visibility.
  std::vector<std::pair<double, std::size_t>> visibilities;
  std::unique_ptr<bool[]> mask;
  int gpu = -1;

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

  // Here and in options(), every member differs from its default, except on the CPU.
  wgridrs::Baselines baselines() const {
    wgridrs::Baselines baselines(uvw, frequencies, band_of_row, band_sizes);
    baselines.flip[1] = true;
    return baselines;
  }

  wgridrs::Options options() const {
    wgridrs::Options options;
    options.oversampling[0] = 1.5;
    options.oversampling[1] = 2.0;
    options.mask = mask.get();
    options.threads = 2;
    options.gpu = gpu;
    return options;
  }

  // Calls f(pixel, visibility, phasor), with the phasor divided by n if requested, for all pairs
  // with a visibility that is used.
  template <typename F>
  void for_each(bool divide_by_n, F f) const {
    for (std::size_t pixel = 0; pixel < geometry.size[0] * geometry.size[1]; ++pixel) {
      const std::array<std::size_t, 2> index{pixel / geometry.size[1], pixel % geometry.size[1]};
      std::array<double, 2> direction;
      for (int axis = 0; axis < 2; ++axis) {
        const double offset = double(index[axis]) - double(geometry.size[axis] / 2);
        direction[axis] = geometry.centre[axis] + offset * geometry.pixel_size[axis];
      }
      const auto [l, m] = direction;
      const double n = std::sqrt(1 - l * l - m * m);
      for (std::size_t i = 0; i < visibilities.size(); ++i) {
        if (!mask[i]) continue;
        const auto [frequency, row] = visibilities[i];
        const double turns = frequency / 299792458.0 *
                             (uvw[3 * row] * l - uvw[3 * row + 1] * m - uvw[3 * row + 2] * (n - 1));
        f(pixel, i, std::polar(divide_by_n ? 1 / n : 1, 2 * std::acos(-1.0) * turns));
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
  const wgridrs::Baselines baselines = observation.baselines();
  const wgridrs::Image &geometry = observation.geometry;
  wgridrs::Options options = observation.options();
  options.epsilon = epsilon;
  options.divide_by_n = divide_by_n;
  const std::size_t pixels = geometry.size[0] * geometry.size[1];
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
  observation.for_each(
      divide_by_n, [&](std::size_t pixel, std::size_t i, std::complex<double> phasor) {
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

  const auto plan = wgridrs::plan<T>(baselines, geometry, options, weights.data());
  std::vector<T> gridded(pixels, T(5));
  wgridrs::grid(plan, visibilities.data(), gridded.data());
  check(error(gridded, expected_image) < epsilon, name + " gridding");

  // Each call only writes to its own elements.
  std::vector<int> reads(count);
  std::atomic<bool> consistent{true};
  std::vector<T> gridded_from(pixels, T(5));
  const auto read = [&](const wgridrs::Run &run, std::complex<T> *output) {
    for (std::size_t i = 0; i < run.count; ++i) {
      const auto [frequency, row] = observation.visibilities[run.index + i];
      const std::size_t first = observation.band_of_row[row] == 0 ? 0 : observation.band_sizes[0];
      if (row != run.row || frequency != observation.frequencies[first + run.channel + i] ||
          output[i] != std::complex<T>()) {
        consistent = false;
      }
      ++reads[run.index + i];
      output[i] = visibilities[run.index + i];
    }
  };
  wgridrs::grid_from(plan, read, gridded_from.data());
  check(error(gridded_from, expected_image) < epsilon, name + " gridding from a function");
  check(consistent, name + " rows and channels of runs");
  check(std::equal(reads.begin(), reads.end(), observation.mask.get()), name + " number of reads");

  std::vector<std::complex<T>> degridded(count, untouched);
  wgridrs::degrid(plan, image.data(), degridded.data());
  check(error(degridded, expected_visibilities) < epsilon, name + " degridding");
  bool unchanged = true;
  for (std::size_t i = 0; i < count; ++i) {
    unchanged &= observation.mask[i] || degridded[i] == untouched;
  }
  check(unchanged, name + " unused visibilities");

  // Containers give the same results as pointers.
  const auto same_plan = wgridrs::plan<T>(baselines, geometry, options, weights);
  std::vector<T> image_copy(pixels);
  wgridrs::grid(same_plan, visibilities, image_copy);
  check(error(image_copy, gridded) < 1e-6, name + " gridding containers");
  wgridrs::grid_from(same_plan, read, image_copy);
  check(error(image_copy, gridded) < 1e-6, name + " gridding from a function to a container");
  std::vector<std::complex<T>> visibilities_copy(count, untouched);
  wgridrs::degrid(same_plan, image, visibilities_copy);
  check(error(visibilities_copy, degridded) < 1e-6, name + " degridding containers");
#if __cplusplus >= 202002L
  wgridrs::grid(plan, std::span(std::as_const(visibilities)), std::span(image_copy));
  check(error(image_copy, gridded) < 1e-6, name + " gridding spans");
  wgridrs::degrid(plan, std::span(std::as_const(image)), std::span(visibilities_copy));
  check(error(visibilities_copy, degridded) < 1e-6, name + " degridding spans");
#endif
}

// Calculates in double precision with visibilities in single precision.
void test_mixed_precision(const Observation &observation) {
  wgridrs::Options options = observation.options();
  options.epsilon = 1e-10;
  const auto plan = wgridrs::plan<double>(observation.baselines(), observation.geometry, options);
  std::vector<double> image(plan.pixels);
  for (std::size_t i = 0; i < plan.pixels; ++i) image[i] = std::cos(double(i * i));

  std::vector<std::complex<double>> exact(plan.visibilities);
  wgridrs::degrid(plan, image, exact);
  const std::vector<std::complex<float>> rounded(exact.begin(), exact.end());
  std::vector<std::complex<float>> visibilities(plan.visibilities);
  wgridrs::degrid(plan, image, visibilities);
  check(error(visibilities, rounded) < 1e-12, "mixed degridding");
  std::vector<std::complex<float>> from_pointers(plan.visibilities);
  wgridrs::degrid(plan, image.data(), from_pointers.data());
  check(error(from_pointers, rounded) < 1e-12, "mixed degridding with pointers");

  const std::vector<std::complex<double>> widened(rounded.begin(), rounded.end());
  std::vector<double> expected(plan.pixels);
  wgridrs::grid(plan, widened, expected);
  wgridrs::grid(plan, rounded, image);
  check(error(image, expected) < 1e-12, "mixed gridding");
  wgridrs::grid(plan, rounded.data(), image.data());
  check(error(image, expected) < 1e-12, "mixed gridding with pointers");
}

void test_memory(const Observation &observation) {
  const wgridrs::Image &geometry = observation.geometry;
  wgridrs::Options options = observation.options();
  const wgridrs::Memory single = wgridrs::memory<float>(geometry, options);
  const wgridrs::Memory twice = wgridrs::memory<double>(geometry, options);
  const std::size_t pixels = geometry.size[0] * geometry.size[1];
  check(single.fixed > pixels * sizeof(std::complex<float>), "fixed memory");
  check(twice.fixed > single.fixed, "fixed memory in double precision");
  check(twice.per_visibility > single.per_visibility, "memory per visibility");
  options.threads = 4;
  check(wgridrs::memory<float>(geometry, options).fixed > single.fixed, "memory of threads");
}

template <typename F>
std::string message_of(F f) {
  try {
    f();
  } catch (const std::invalid_argument &error) {
    return error.what();
  }
  return "";
}

void test_sizes(const Observation &observation) {
  const std::vector<double> short_uvw(4);
  check(message_of([&] { wgridrs::Baselines(short_uvw, observation.frequencies); }) ==
            "uvw has 4 elements instead of 3",
        "size of uvw");
  const std::vector<std::size_t> short_bands(39);
  check(message_of([&] {
          wgridrs::Baselines(observation.uvw, observation.frequencies, short_bands,
                             observation.band_sizes);
        }) == "band_of_row has 39 elements instead of 40",
        "size of band_of_row");

  const wgridrs::Baselines baselines = observation.baselines();
  const wgridrs::Image &geometry = observation.geometry;
  std::vector<float> image(geometry.size[0] * geometry.size[1]);
  std::vector<std::complex<float>> visibilities(observation.visibilities.size());
  const auto plan = wgridrs::plan<float>(baselines, geometry);
  check(plan.visibilities == visibilities.size(), "number of visibilities");
  check(plan.pixels == image.size(), "number of pixels");
  std::vector<float> short_image(3);
  std::vector<std::complex<float>> short_visibilities(3);
  const std::string wrong = " has 3 elements instead of ";
  const auto rejects = [&](const std::string &name, auto f) {
    check(message_of(f).find(name + wrong) == 0, "size of " + name);
  };
  rejects("weights",
          [&] { wgridrs::plan<float>(baselines, geometry, wgridrs::Options(), short_image); });
  rejects("visibilities", [&] { wgridrs::grid(plan, short_visibilities, image); });
  rejects("image", [&] { wgridrs::grid(plan, visibilities, short_image); });
  rejects("image", [&] {
    wgridrs::grid_from(plan, [](const wgridrs::Run &, std::complex<float> *) {}, short_image);
  });
  rejects("image", [&] { wgridrs::degrid(plan, short_image, visibilities); });
  rejects("visibilities", [&] { wgridrs::degrid(plan, image, short_visibilities); });
}

void test_errors(const Observation &observation) {
  const wgridrs::Baselines baselines = observation.baselines();
  const wgridrs::Image odd({23, 36}, {0.02, 0.01});
  std::string message = message_of([&] { wgridrs::plan<float>(baselines, odd); });
  check(message.find("23") != std::string::npos, "message for an odd image size");
  message = message_of([&] { wgridrs::memory<float>(odd); });
  check(message.find("23") != std::string::npos, "message of a failed estimate");

  const std::vector<std::size_t> unknown_bands(40, 2);
  message = message_of([&] {
    wgridrs::plan<float>(wgridrs::Baselines(observation.uvw, observation.frequencies, unknown_bands,
                                            observation.band_sizes),
                         observation.geometry);
  });
  check(message.find("band 2") != std::string::npos, "message for an unknown band");

  wgridrs::Options options;
  options.gpu = 1000;
  message = message_of([&] { wgridrs::plan<float>(baselines, observation.geometry, options); });
  check(message.find("GPU with index 1000") != std::string::npos, "message for a missing GPU");

  const auto plan = wgridrs::plan<float>(baselines, observation.geometry);
  std::vector<float> image(plan.pixels);
  message.clear();
  try {
    wgridrs::grid_from(
        plan,
        [](const wgridrs::Run &, std::complex<float> *) {
          throw std::runtime_error("from the callback");
        },
        image.data());
  } catch (const std::runtime_error &error) {
    message = error.what();
  }
  check(message == "from the callback", "exception in a callback");
}

}  // namespace

int main() {
  check(std::string(wgridrs::version()) == wgridrs_version(), "version");
  Observation observation;
  test_results<float>(observation, 1e-4, true, "single");
  test_results<double>(observation, 1e-9, false, "double");
  test_mixed_precision(observation);
  test_memory(observation);
  test_sizes(observation);
  test_errors(observation);
#ifdef TEST_GPU
  observation.gpu = 0;
  test_results<float>(observation, 1e-4, true, "single on a GPU");
  test_results<double>(observation, 1e-9, false, "double on a GPU");
#endif
  return failures == 0 ? 0 : 1;
}
