// C++17 interface to wgridrs. See wgridrs.h for the conventions and the members of the records.
//
// Functions take arrays as pointers, or as std::vector, std::span and other contiguous containers.
// They throw std::invalid_argument if a container has the wrong size. grid(), grid_from() and
// degrid() throw std::runtime_error if a GPU fails. The result is then not usable.

#ifndef WGRIDRS_HPP
#define WGRIDRS_HPP

#include <array>
#include <atomic>
#include <complex>
#include <cstddef>
#include <exception>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "wgridrs.h"

namespace wgridrs {

using Memory = wgridrs_memory;
using Run = wgridrs_run;

namespace internal {

template <typename T>
struct Interface;

template <>
struct Interface<float> {
  using Plan = wgridrs_plan_f32;
  using Complex = wgridrs_complex_f32;
  static constexpr auto weight_image = wgridrs_weight_image_f32;
  static constexpr auto memory = wgridrs_memory_f32;
  static constexpr auto create = wgridrs_plan_new_f32;
  static constexpr auto destroy = wgridrs_plan_free_f32;
  static constexpr auto grid = wgridrs_grid_f32;
  static constexpr auto grid_from = wgridrs_grid_from_f32;
  static constexpr auto degrid = wgridrs_degrid_f32;
};

template <>
struct Interface<double> {
  using Plan = wgridrs_plan_f64;
  using Complex = wgridrs_complex_f64;
  static constexpr auto weight_image = wgridrs_weight_image_f64;
  static constexpr auto memory = wgridrs_memory_f64;
  static constexpr auto create = wgridrs_plan_new_f64;
  static constexpr auto destroy = wgridrs_plan_free_f64;
  static constexpr auto grid = wgridrs_grid_f64;
  static constexpr auto grid_from = wgridrs_grid_from_f64;
  static constexpr auto degrid = wgridrs_degrid_f64;
};

template <typename T>
struct Deleter {
  void operator()(typename Interface<T>::Plan *plan) const { Interface<T>::destroy(plan); }
};

// Is void, but only exists if all types are contiguous containers.
template <typename... Types>
using IfContainers = std::void_t<decltype(std::data(std::declval<Types &>()))...>;

template <typename Container>
auto data(const char *name, Container &container, std::size_t size) {
  if (std::size(container) != size) {
    throw std::invalid_argument(std::string(name) + " has " + std::to_string(std::size(container)) +
                                " elements instead of " + std::to_string(size));
  }
  return std::data(container);
}

// Throws the last error if a transform has failed.
inline void check(bool succeeded) {
  if (!succeeded) throw std::runtime_error(wgridrs_last_error());
}

// Numbers of visibilities for each row and channel, and of images. The A-terms can be null.
inline std::size_t count_correlations(const wgridrs_a_terms *a_terms) {
  if (a_terms == nullptr) return 1;
  return a_terms->polarisation == WGRIDRS_FULL ? 4 : 2;
}
inline std::size_t count_images(const wgridrs_a_terms *a_terms) {
  return a_terms != nullptr && a_terms->polarisation == WGRIDRS_FULL ? 4 : 1;
}

inline std::size_t count_visibilities(const wgridrs_baselines &baselines,
                                      const wgridrs_options &options) {
  const std::size_t correlations = count_correlations(options.a_terms);
  if (baselines.band_of_row == nullptr) return correlations * baselines.rows * baselines.channels;
  std::size_t count = 0;
  for (std::size_t row = 0; row < baselines.rows; ++row) {
    const std::size_t band = baselines.band_of_row[row];
    // Making the plan reports other bands.
    if (band < baselines.bands) count += baselines.band_sizes[band];
  }
  return correlations * count;
}

}  // namespace internal

// Coordinates of the visibilities. Refers to arrays, which must outlive it and the plans made from
// it.
struct Baselines : wgridrs_baselines {
  Baselines() : wgridrs_baselines{} {}

  // For rows that all have the same channels.
  template <typename Uvw, typename Frequencies>
  Baselines(const Uvw &uvw, const Frequencies &frequencies) : Baselines() {
    this->uvw = internal::data("uvw", uvw, std::size(uvw) / 3 * 3);
    this->rows = std::size(uvw) / 3;
    this->frequencies = std::data(frequencies);
    this->channels = std::size(frequencies);
  }

  // For rows that differ in their channels.
  template <typename Uvw, typename Frequencies, typename BandOfRow, typename BandSizes>
  Baselines(const Uvw &uvw, const Frequencies &frequencies, const BandOfRow &band_of_row,
            const BandSizes &band_sizes)
      : Baselines(uvw, frequencies) {
    this->band_of_row = internal::data("band_of_row", band_of_row, rows);
    this->band_sizes = std::data(band_sizes);
    this->bands = std::size(band_sizes);
  }
};

// Position of the image pixels on the sky.
struct Image : wgridrs_image {
  Image(std::array<std::size_t, 2> size, std::array<double, 2> pixel_size,
        std::array<double, 2> centre = {})
      : wgridrs_image{{size[0], size[1]}, {pixel_size[0], pixel_size[1]}, {centre[0], centre[1]}} {}
};

// The directions in which A-terms need the responses. See wgridrs_raster. Throws
// std::invalid_argument on failure.
inline Image raster(const wgridrs_image &image, double extent) {
  Image result({}, {});
  if (!wgridrs_raster(&image, extent, &result)) throw std::invalid_argument(wgridrs_last_error());
  return result;
}

// Responses of the stations that depend on direction, for Options::a_terms. Refers to arrays, which
// must outlive it and the plans made from it.
struct ATerms : wgridrs_a_terms {
  ATerms() : wgridrs_a_terms{} {}

  // The responses are std::complex<float>, with four elements for each 2 × 2 matrix.
  template <typename Responses, typename SetOfRow, typename StationsOfRow>
  ATerms(const Responses &responses, std::size_t stations, const SetOfRow &set_of_row,
         const StationsOfRow &stations_of_row, double extent,
         wgridrs_polarisation polarisation = WGRIDRS_INTENSITY)
      : ATerms() {
    this->matrices = std::size(responses) / 4;
    const std::complex<float> *elements = internal::data("responses", responses, 4 * matrices);
    this->responses = reinterpret_cast<const wgridrs_complex_f32 *>(elements);
    this->stations = stations;
    this->rows = std::size(set_of_row);
    this->set_of_row = std::data(set_of_row);
    this->stations_of_row = internal::data("stations_of_row", stations_of_row, 2 * rows);
    this->extent = extent;
    this->polarisation = polarisation;
  }
};

// Overwrites weights with the sum of weights of each pixel for images with A-terms. This is one
// image, or ten for WGRIDRS_FULL. See wgridrs_weight_image_f32. Throws std::invalid_argument on
// failure.
template <typename T>
void weight_image(const wgridrs_image &image, const wgridrs_a_terms &a_terms,
                  const double *weight_of_row, T *weights) {
  if (!internal::Interface<T>::weight_image(&image, &a_terms, weight_of_row, weights)) {
    throw std::invalid_argument(wgridrs_last_error());
  }
}

template <typename WeightOfRow, typename Weights>
internal::IfContainers<const WeightOfRow, Weights> weight_image(const wgridrs_image &image,
                                                                const wgridrs_a_terms &a_terms,
                                                                const WeightOfRow &weight_of_row,
                                                                Weights &&weights) {
  const std::size_t images = internal::count_images(&a_terms);
  weight_image(image, a_terms,
               internal::data("weight_of_row", weight_of_row,
                              internal::count_correlations(&a_terms) * a_terms.rows),
               internal::data("weights", weights,
                              images * (images + 1) / 2 * image.size[0] * image.size[1]));
}

// Accuracy and selection of the visibilities.
struct Options : wgridrs_options {
  Options() : wgridrs_options(wgridrs_options_default()) {}
};

// Everything that does not depend on the visibilities or the image. T is float or double.
//
// A plan can be used any number of times, in both directions, and from several threads at once.
template <typename T>
struct Plan {
  std::unique_ptr<typename internal::Interface<T>::Plan, internal::Deleter<T>> handle;
  std::size_t visibilities;
  std::size_t pixels;
};

// Version of the library. See wgridrs_version.
inline const char *version() { return wgridrs_version(); }

// Estimates the memory of a Plan<T> and its transforms. See wgridrs_memory_f32. Throws
// std::invalid_argument if the plan could not be made.
template <typename T>
Memory memory(const wgridrs_image &image, const wgridrs_options &options = Options()) {
  Memory result;
  if (!internal::Interface<T>::memory(&image, &options, &result)) {
    throw std::invalid_argument(wgridrs_last_error());
  }
  return result;
}

// Makes a plan. The arrays in baselines, options and A-terms, and the weights, must outlive it and
// stay unchanged. Throws std::invalid_argument if the plan cannot be made.
template <typename T>
Plan<T> plan(const wgridrs_baselines &baselines, const wgridrs_image &image,
             const wgridrs_options &options = Options(), const T *weights = nullptr) {
  Plan<T> result{decltype(Plan<T>::handle)(
                     internal::Interface<T>::create(&baselines, &image, &options, weights)),
                 internal::count_visibilities(baselines, options),
                 internal::count_images(options.a_terms) * image.size[0] * image.size[1]};
  if (!result.handle) throw std::invalid_argument(wgridrs_last_error());
  return result;
}

template <typename T, typename Weights, typename = internal::IfContainers<Weights>>
Plan<T> plan(const wgridrs_baselines &baselines, const wgridrs_image &image,
             const wgridrs_options &options, const Weights &weights) {
  const T *data =
      internal::data("weights", weights, internal::count_visibilities(baselines, options));
  return plan<T>(baselines, image, options, data);
}

// Overwrites image with the dirty image, the sum over all visibilities V of Re(V exp(+i phase)).
//
// Takes less time if some visibilities are zero, for example because they are flagged. A
// Plan<double> also accepts visibilities in single precision.
template <typename T>
void grid(const Plan<T> &plan, const std::complex<T> *visibilities, T *image) {
  using Interface = internal::Interface<T>;
  internal::check(
      Interface::grid(plan.handle.get(),
                      reinterpret_cast<const typename Interface::Complex *>(visibilities), image));
}

inline void grid(const Plan<double> &plan, const std::complex<float> *visibilities, double *image) {
  internal::check(wgridrs_grid_mixed(
      plan.handle.get(), reinterpret_cast<const wgridrs_complex_f32 *>(visibilities), image));
}

template <typename T, typename Visibilities, typename Image>
internal::IfContainers<const Visibilities, Image> grid(const Plan<T> &plan,
                                                       const Visibilities &visibilities,
                                                       Image &&image) {
  grid(plan, internal::data("visibilities", visibilities, plan.visibilities),
       internal::data("image", image, plan.pixels));
}

// Like grid(), but gets the visibilities from a function
// void(const Run &run, std::complex<T> *visibilities).
//
// The function stores the visibilities of consecutive channels of one row in an array of run.count
// elements, which are initially zero. The runs cover each visibility that is used once. They come
// in no particular order and from several threads at once. If the function throws, the first
// exception is passed on and the image is not usable.
template <typename T, typename Read>
void grid_from(const Plan<T> &plan, Read &&read, T *image) {
  using Complex = typename internal::Interface<T>::Complex;
  struct Context {
    std::remove_reference_t<Read> &read;
    std::atomic<bool> failed{false};
    std::exception_ptr exception{};
  } context{read};
  const auto call = [](void *argument, const Run *run, Complex *visibilities) {
    Context &context = *static_cast<Context *>(argument);
    if (context.failed.load(std::memory_order_relaxed)) return;
    try {
      context.read(*run, reinterpret_cast<std::complex<T> *>(visibilities));
    } catch (...) {
      if (!context.failed.exchange(true)) context.exception = std::current_exception();
    }
  };
  const bool succeeded =
      internal::Interface<T>::grid_from(plan.handle.get(), call, &context, image);
  if (context.exception) std::rethrow_exception(context.exception);
  internal::check(succeeded);
}

template <typename T, typename Read, typename Image>
internal::IfContainers<Image> grid_from(const Plan<T> &plan, Read &&read, Image &&image) {
  T *data = internal::data("image", image, plan.pixels);
  grid_from(plan, read, data);
}

// Predicts visibilities, the sum over all pixels I of I exp(−i phase). Leaves visibilities that are
// not used unchanged.
//
// A Plan<double> can also store visibilities in single precision.
template <typename T>
void degrid(const Plan<T> &plan, const T *image, std::complex<T> *visibilities) {
  using Interface = internal::Interface<T>;
  internal::check(Interface::degrid(plan.handle.get(), image,
                                    reinterpret_cast<typename Interface::Complex *>(visibilities)));
}

inline void degrid(const Plan<double> &plan, const double *image,
                   std::complex<float> *visibilities) {
  internal::check(wgridrs_degrid_mixed(plan.handle.get(), image,
                                       reinterpret_cast<wgridrs_complex_f32 *>(visibilities)));
}

template <typename T, typename Image, typename Visibilities>
internal::IfContainers<const Image, Visibilities> degrid(const Plan<T> &plan, const Image &image,
                                                         Visibilities &&visibilities) {
  degrid(plan, internal::data("image", image, plan.pixels),
         internal::data("visibilities", visibilities, plan.visibilities));
}

}  // namespace wgridrs

#endif
