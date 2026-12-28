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

// Direction cosines of a pixel.
std::array<double, 2> direction_of(const wgridrs::Image &image, std::size_t pixel) {
  const std::array<std::size_t, 2> index{pixel / image.size[1], pixel % image.size[1]};
  std::array<double, 2> direction;
  for (int axis = 0; axis < 2; ++axis) {
    const double offset = double(index[axis]) - double(image.size[axis] / 2);
    direction[axis] = image.centre[axis] + offset * image.pixel_size[axis];
  }
  return direction;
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

  // Calls f(pixel, visibility, phasor), with the phasor divided by n if requested, for all pairs.
  template <typename F>
  void for_each(bool divide_by_n, F f) const {
    for (std::size_t pixel = 0; pixel < geometry.size[0] * geometry.size[1]; ++pixel) {
      const auto [l, m] = direction_of(geometry, pixel);
      const double n = std::sqrt(1 - l * l - m * m);
      for (std::size_t i = 0; i < visibilities.size(); ++i) {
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
        if (!observation.mask[i]) return;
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

// Two sets of responses of three stations. They differ between all axes.
struct Beams {
  static constexpr double kExtent = 4;
  static constexpr std::size_t kStations = 3;
  std::vector<std::complex<float>> responses;
  std::vector<std::size_t> set_of_row;
  std::vector<std::size_t> stations_of_row;

  explicit Beams(const Observation &observation) {
    const wgridrs::Image raster = wgridrs::raster(observation.geometry, kExtent);
    for (std::size_t response = 0; response < 2 * kStations; ++response) {
      for (std::size_t pixel = 0; pixel < raster.size[0] * raster.size[1]; ++pixel) {
        for (std::size_t element = 0; element < 4; ++element) {
          responses.emplace_back(evaluate(response, direction_of(raster, pixel), element));
        }
      }
    }
    for (std::size_t row = 0; row < observation.band_of_row.size(); ++row) {
      set_of_row.push_back(row / 25);
      stations_of_row.push_back(row % 3);
      stations_of_row.push_back((row + 1) % 3);
    }
  }

  static std::complex<double> evaluate(std::size_t response, std::array<double, 2> direction,
                                       std::size_t element) {
    const auto [l, m] = direction;
    const double amplitude = element == 0 || element == 3 ? 1 : 0.2;
    return std::polar(amplitude * (1 - l * l), double(response) * l - 2.0 * double(element) * m);
  }

  wgridrs::ATerms a_terms(wgridrs_polarisation polarisation = WGRIDRS_INTENSITY) const {
    return {responses, kStations, set_of_row, stations_of_row, kExtent, polarisation};
  }

  // Factor from the intensity to XX or YY.
  std::complex<double> factor(std::size_t row, std::array<double, 2> direction,
                              std::size_t feed) const {
    std::complex<double> sum;
    for (std::size_t element = 2 * feed; element < 2 * feed + 2; ++element) {
      const auto response = [&](int i) {
        const std::size_t station = stations_of_row[2 * row + i];
        return evaluate(set_of_row[row] * kStations + station, direction, element);
      };
      sum += response(0) * std::conj(response(1));
    }
    return sum;
  }
};

#ifdef TEST_GPU
void test_a_terms(const Observation &observation) {
  const Beams beams(observation);
  const wgridrs::ATerms a_terms = beams.a_terms();
  wgridrs::Options options = observation.options();
  options.a_terms = &a_terms;
  const std::size_t count = observation.visibilities.size();
  std::vector<float> weights(2 * count);
  const auto mask = std::make_unique<bool[]>(weights.size());
  for (std::size_t i = 0; i < weights.size(); ++i) {
    weights[i] = 1 + i % 2;
    mask[i] = i % 7 != 0;
  }
  options.mask = mask.get();
  const auto plan =
      wgridrs::plan<float>(observation.baselines(), observation.geometry, options, weights);
  check(plan.visibilities == 2 * count, "number of visibilities with A-terms");

  std::mt19937 random(3);
  std::uniform_real_distribution<float> value(-1, 1);
  std::vector<std::complex<float>> visibilities(plan.visibilities);
  for (auto &visibility : visibilities) visibility = {value(random), value(random)};
  std::vector<float> model(plan.pixels);
  for (float &pixel : model) pixel = value(random);
  std::vector<double> exact_image(plan.pixels);
  std::vector<std::complex<double>> exact_visibilities(plan.visibilities);
  observation.for_each(false, [&](std::size_t pixel, std::size_t i, std::complex<double> phasor) {
    const auto direction = direction_of(observation.geometry, pixel);
    for (std::size_t feed = 0; feed < 2; ++feed) {
      const std::size_t index = 2 * i + feed;
      if (!mask[index]) continue;
      const std::complex<double> factor =
          double(weights[index]) * std::conj(phasor) *
          beams.factor(observation.visibilities[i].second, direction, feed);
      exact_visibilities[index] += double(model[pixel]) * factor;
      const auto value = std::complex<double>(visibilities[index]) * std::conj(factor);
      exact_image[pixel] += 0.5 * value.real();
    }
  });

  const std::vector<float> expected_image(exact_image.begin(), exact_image.end());
  std::vector<float> image(plan.pixels);
  wgridrs::grid(plan, visibilities, image);
  check(error(image, expected_image) < options.epsilon, "gridding with A-terms");
  const auto read = [&](const wgridrs::Run &run, std::complex<float> *output) {
    std::copy_n(&visibilities[run.index], run.count, output);
  };
  wgridrs::grid_from(plan, read, image);
  check(error(image, expected_image) < options.epsilon, "gridding from a function with A-terms");
  const std::vector<std::complex<float>> expected_visibilities(exact_visibilities.begin(),
                                                               exact_visibilities.end());
  std::vector<std::complex<float>> predicted(plan.visibilities);
  wgridrs::degrid(plan, model, predicted);
  check(error(predicted, expected_visibilities) < options.epsilon, "degridding with A-terms");
  check(wgridrs::memory<float>(observation.geometry, options).fixed > 0, "memory with A-terms");

  // Without weights for XY and YX, the image of Stokes I does not change.
  const wgridrs::ATerms full = beams.a_terms(WGRIDRS_FULL);
  options.a_terms = &full;
  options.mask = nullptr;
  std::vector<std::complex<float>> of_all;
  for (std::size_t i = 0; i < plan.visibilities; i += 2) {
    const auto value = [&](std::size_t k) { return mask[k] ? weights[k] * visibilities[k] : 0; };
    of_all.insert(of_all.end(), {value(i), 0, 0, value(i + 1)});
  }
  const auto of_stokes =
      wgridrs::plan<float>(observation.baselines(), observation.geometry, options);
  check(of_stokes.visibilities == of_all.size() && of_stokes.pixels == 4 * plan.pixels,
        "sizes with all correlations");
  std::vector<float> images(of_stokes.pixels);
  wgridrs::grid(of_stokes, of_all, images);
  images.resize(plan.pixels);
  check(error(images, expected_image) < options.epsilon, "gridding all correlations");
}
#endif

template <typename F>
std::string message_of(F f) {
  try {
    f();
  } catch (const std::invalid_argument &error) {
    return error.what();
  }
  return "";
}

void test_weight_image(const Observation &observation) {
  const Beams beams(observation);
  const wgridrs::Image &geometry = observation.geometry;
  std::vector<double> weight_of_row;
  for (std::size_t i = 0; i < beams.stations_of_row.size(); ++i) weight_of_row.push_back(i % 5);
  std::vector<double> expected;
  for (std::size_t pixel = 0; pixel < geometry.size[0] * geometry.size[1]; ++pixel) {
    double sum = 0;
    for (std::size_t row = 0; row < beams.set_of_row.size(); ++row) {
      for (std::size_t feed = 0; feed < 2; ++feed) {
        const auto direction = direction_of(geometry, pixel);
        sum += weight_of_row[2 * row + feed] * std::norm(beams.factor(row, direction, feed));
      }
    }
    expected.push_back(0.5 * sum);
  }
  std::vector<double> weights(expected.size());
  wgridrs::weight_image(geometry, beams.a_terms(), weight_of_row, weights);
  check(error(weights, expected) < 1e-3, "weight image");

  // Without weights for XY and YX, the element for Stokes I does not change.
  const wgridrs::ATerms full = beams.a_terms(WGRIDRS_FULL);
  std::vector<double> of_all;
  for (std::size_t i = 0; i < weight_of_row.size(); i += 2) {
    of_all.insert(of_all.end(), {weight_of_row[i], 0, 0, weight_of_row[i + 1]});
  }
  std::vector<double> matrices(10 * expected.size());
  wgridrs::weight_image(geometry, full, of_all, matrices);
  matrices.resize(expected.size());
  check(error(matrices, expected) < 1e-3, "weight images");

  weight_of_row.pop_back();
  check(message_of([&] {
          wgridrs::weight_image(geometry, beams.a_terms(), weight_of_row, weights);
        }) == "weight_of_row has 79 elements instead of 80",
        "size of weight_of_row");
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

  const Beams beams(observation);
  check(message_of([&] {
          wgridrs::ATerms(std::vector<std::complex<float>>(6), 3, beams.set_of_row,
                          beams.stations_of_row, 1);
        }) == "responses has 6 elements instead of 4",
        "size of responses");
  check(message_of([&] {
          wgridrs::ATerms(beams.responses, 3, beams.set_of_row, beams.set_of_row, 1);
        }) == "stations_of_row has 40 elements instead of 80",
        "size of stations_of_row");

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

  const Beams beams(observation);
  const wgridrs::ATerms a_terms = beams.a_terms();
  options.gpu = -1;
  options.a_terms = &a_terms;
  message = message_of([&] { wgridrs::plan<float>(baselines, observation.geometry, options); });
  check(message.find("need a GPU") != std::string::npos, "message for A-terms on the CPU");
  message = message_of([&] { wgridrs::raster(observation.geometry, -1); });
  check(message.find("extent -1") != std::string::npos, "message for a negative extent");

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
  test_weight_image(observation);
  test_memory(observation);
  test_sizes(observation);
  test_errors(observation);
#ifdef TEST_GPU
  observation.gpu = 0;
  test_results<float>(observation, 1e-4, true, "single on a GPU");
  test_results<double>(observation, 1e-9, false, "double on a GPU");
  test_a_terms(observation);
#endif
  return failures == 0 ? 0 : 1;
}
