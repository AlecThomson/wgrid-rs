// Tests the code in docs/c.md, which continues examples/image.cpp.

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdio>
#include <memory>
#include <span>
#include <vector>
#include <wgridrs.hpp>

namespace {

constexpr std::size_t kSource = 300 * 512 + 200;

int failures = 0;

void check(bool passed, const char *name) {
  if (!passed) {
    std::fprintf(stderr, "failed: %s\n", name);
    ++failures;
  }
}

template <typename T>
bool has_source(const std::vector<T> &image, double sum_of_weights) {
  return std::abs(image[kSource] / sum_of_weights - 2) < 1e-3;
}

std::vector<double> make_uvw() {
  std::vector<double> uvw;
  for (int row = 0; row < 1000; ++row) {
    const double length = 3.0 * row;
    uvw.insert(uvw.end(),
               {length * std::cos(2.4 * row), length * std::sin(2.4 * row), 0.1 * length});
  }
  return uvw;
}

// The variables of the example.
const std::vector<double> uvw = make_uvw();
const std::vector<double> frequencies{1.0e9, 1.1e9, 1.2e9, 1.3e9};
const wgridrs::Baselines baselines(uvw, frequencies);
const wgridrs::Image geometry({512, 512}, {2.4e-5, 2.4e-5});
const wgridrs::Plan<float> plan = wgridrs::plan<float>(baselines, geometry);
std::vector<float> model(plan.pixels);
std::vector<std::complex<float>> visibilities(plan.visibilities);

void test_spans() {
  std::vector<std::complex<float>> visibilities = ::visibilities;
  visibilities.resize(5000);
  std::vector<float> image(plan.pixels);
  // Begin span
  wgridrs::grid(plan, std::span(visibilities).first(plan.visibilities), image);
  // End span
  check(has_source(image, 4000), "span");
}

void test_weights() {
  std::vector<float> weights(4000);
  const auto used = std::make_unique<bool[]>(weights.size());
  double sum = 0;
  for (std::size_t i = 0; i < weights.size(); ++i) {
    weights[i] = 1 + i % 3;
    used[i] = i % 5 != 0;
    if (used[i]) sum += weights[i];
  }
  wgridrs::Options options;
  // Begin weights
  options.mask = used.get();
  const auto plan = wgridrs::plan<float>(baselines, geometry, options, weights);
  // End weights
  std::vector<float> image(plan.pixels);
  wgridrs::grid(plan, visibilities, image);
  check(has_source(image, sum), "weights");
}

void test_double_precision() {
  wgridrs::Options options;
  // Begin double precision
  options.epsilon = 1e-10;
  const auto plan = wgridrs::plan<double>(baselines, geometry, options);
  std::vector<double> image(plan.pixels);
  wgridrs::grid(plan, visibilities, image);
  // End double precision
  check(has_source(image, 4000), "double precision");
}

void test_function() {
  std::vector<std::complex<float>> gains(1000);
  std::vector<std::complex<float>> visibilities = ::visibilities;
  for (std::size_t row = 0; row < gains.size(); ++row) {
    gains[row] = std::polar(1.0f, float(row));
    for (std::size_t channel = 0; channel < 4; ++channel) {
      visibilities[4 * row + channel] /= gains[row];
    }
  }
  std::vector<float> image(plan.pixels);
  // Begin function
  const auto read = [&](const wgridrs::Run &run, std::complex<float> *output) {
    const std::complex<float> gain = gains[run.row];
    for (std::size_t i = 0; i < run.count; ++i) output[i] = gain * visibilities[run.index + i];
  };
  wgridrs::grid_from(plan, read, image);
  // End function
  check(has_source(image, 4000), "function");
}

void test_bands() {
  const std::vector<double> frequencies{1.0e9, 1.1e9, 1.2e9, 1.3e9, 1.0e9, 1.1e9};
  const std::vector<std::size_t> band_sizes{4, 2};
  std::vector<std::size_t> band_of_row(1000);
  for (std::size_t row = 0; row < band_of_row.size(); ++row) band_of_row[row] = row % 2;
  // Begin bands
  // The frequencies of all bands follow one another.
  const wgridrs::Baselines baselines(uvw, frequencies, band_of_row, band_sizes);
  // End bands
  const auto plan = wgridrs::plan<float>(baselines, geometry);
  std::vector<std::complex<float>> predicted(3000);
  wgridrs::degrid(plan, model, predicted);
  float difference = 0;
  for (std::size_t i = 0; i < predicted.size(); ++i) {
    difference = std::max(difference, std::abs(predicted[i] - visibilities[i / 6 * 8 + i % 6]));
  }
  check(difference < 1e-3, "bands");
}

void test_memory() {
  const wgridrs::Options options;
  const std::size_t available = std::size_t(1) << 30;
  // Begin memory
  const wgridrs::Memory memory = wgridrs::memory<float>(geometry, options);
  const std::size_t count = (available - memory.fixed) / memory.per_visibility;
  // End memory
  check(count > 4000, "memory");
}

void test_threads() {
  wgridrs::Options options;
  // Begin threads
  options.threads = 4;
  // End threads
  const auto plan = wgridrs::plan<float>(baselines, geometry, options);
  std::vector<float> image(plan.pixels);
  wgridrs::grid(plan, visibilities, image);
  check(has_source(image, 4000), "threads");
}

#ifdef TEST_GPU
void test_gpu() {
  wgridrs::Options options;
  // Begin gpu
  options.gpu = 0;
  // End gpu
  const auto plan = wgridrs::plan<float>(baselines, geometry, options);
  std::vector<float> image(plan.pixels);
  wgridrs::grid(plan, visibilities, image);
  check(has_source(image, 4000), "gpu");
}

// The responses of a feed to both polarisations of the sky are next to each other.
std::array<std::complex<float>, 4> beam(std::size_t, double, double) { return {1, 0, 0, 1}; }

void test_a_terms() {
  const double dish_diameter = 25;
  const double wavelength = 0.2;
  const std::vector<std::size_t> set_of_row(1000);
  std::vector<std::size_t> stations_of_row;
  for (int row = 0; row < 1000; ++row) stations_of_row.insert(stations_of_row.end(), {0, 1});
  wgridrs::Options options;
  options.gpu = 0;
  // Begin a-terms
  const double extent = dish_diameter / wavelength;
  const wgridrs::Image raster = wgridrs::raster(geometry, extent);
  const std::size_t stations = 2;
  std::vector<std::complex<float>> responses;
  for (std::size_t station = 0; station < stations; ++station) {
    for (std::size_t i = 0; i < raster.size[0]; ++i) {
      for (std::size_t j = 0; j < raster.size[1]; ++j) {
        const double l = raster.centre[0] + (i - raster.size[0] / 2.0) * raster.pixel_size[0];
        const double m = raster.centre[1] + (j - raster.size[1] / 2.0) * raster.pixel_size[1];
        for (const std::complex<float> element : beam(station, l, m)) responses.push_back(element);
      }
    }
  }
  const wgridrs::ATerms a_terms(responses, stations, set_of_row, stations_of_row, extent);
  options.a_terms = &a_terms;
  const auto plan = wgridrs::plan<float>(baselines, geometry, options);
  // End a-terms
  std::vector<std::complex<float>> both;
  for (const std::complex<float> visibility : visibilities) both.insert(both.end(), 2, visibility);
  // Begin weight image
  std::vector<float> image(plan.pixels);
  wgridrs::grid(plan, both, image);
  // There are four channels, whose weights are one.
  const std::vector<double> weight_of_row(2 * 1000, 4.0);
  std::vector<float> weights(plan.pixels);
  wgridrs::weight_image(geometry, a_terms, weight_of_row, weights);
  for (std::size_t pixel = 0; pixel < plan.pixels; ++pixel) image[pixel] /= weights[pixel];
  // End weight image
  check(has_source(image, 1), "a-terms");
}
#endif

}  // namespace

int main() {
  model[kSource] = 2;
  wgridrs::degrid(plan, model, visibilities);
  test_spans();
  test_weights();
  test_double_precision();
  test_function();
  test_bands();
  test_memory();
  test_threads();
#ifdef TEST_GPU
  test_gpu();
  test_a_terms();
#endif
  return failures == 0 ? 0 : 1;
}
