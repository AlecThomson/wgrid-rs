// C interface to the ducc0 wgridder. Mirrors the declarations in src/lib.rs.

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>

#include "ducc0/infra/mav.h"
#include "ducc0/infra/threading.h"
#include "ducc0/wgridder/wgridder.h"

namespace {

using ducc0::cmav;
using ducc0::vmav;
using std::complex;

// ducc's defaults for the oversampling range.
constexpr double sigma_min = 1.1;
constexpr double sigma_max = 2.6;

struct Problem {
  const double *uvw;
  const uint64_t *band_of_row;
  size_t rows;
  const uint64_t *band_sizes;
  size_t bands;
  const double *frequencies;
  size_t frequency_count;
  size_t visibilities;
  size_t size[2];
  double pixel_size[2];
  double centre[2];
  double epsilon;
  size_t threads;
  bool w_correction;
  bool divide_by_n;
};

template <typename F>
bool guarded(char *message, size_t capacity, F &&run) {
  const auto fail = [&](const char *what) {
    const size_t length = std::min(std::strlen(what), capacity - 1);
    std::memcpy(message, what, length);
    message[length] = '\0';
    return false;
  };
  try {
    run();
    return true;
  } catch (const std::exception &e) {
    return fail(e.what());
  } catch (...) {
    return fail("unknown exception");
  }
}

template <typename T>
bool grid(const Problem &p, const complex<T> *visibilities, T *image, char *message,
          size_t capacity) {
  return guarded(message, capacity, [&] {
    ducc0::ms2dirty_bda<T, T, T, cmav<complex<T>, 1>, T>(
        cmav<double, 2>(p.uvw, {p.rows, 3}), cmav<uint64_t, 1>(p.band_of_row, {p.rows}),
        cmav<uint64_t, 1>(p.band_sizes, {p.bands}),
        cmav<double, 1>(p.frequencies, {p.frequency_count}),
        cmav<complex<T>, 1>(visibilities, {p.visibilities}), cmav<T, 1>(nullptr, {0}),
        cmav<uint8_t, 1>(nullptr, {0}), p.pixel_size[0], p.pixel_size[1], p.epsilon, p.w_correction,
        p.threads, vmav<T, 2>(image, {p.size[0], p.size[1]}), 0, false, false, false, p.divide_by_n,
        sigma_min, sigma_max, p.centre[0], p.centre[1], true);
  });
}

template <typename T>
bool degrid(const Problem &p, const T *image, complex<T> *visibilities, char *message,
            size_t capacity) {
  return guarded(message, capacity, [&] {
    ducc0::dirty2ms_bda<T, T, T, T>(
        cmav<double, 2>(p.uvw, {p.rows, 3}), cmav<uint64_t, 1>(p.band_of_row, {p.rows}),
        cmav<uint64_t, 1>(p.band_sizes, {p.bands}),
        cmav<double, 1>(p.frequencies, {p.frequency_count}),
        cmav<T, 2>(image, {p.size[0], p.size[1]}), cmav<T, 1>(nullptr, {0}),
        cmav<uint8_t, 1>(nullptr, {0}), p.pixel_size[0], p.pixel_size[1], p.epsilon, p.w_correction,
        p.threads, vmav<complex<T>, 1>(visibilities, {p.visibilities}), 0, false, false, false,
        p.divide_by_n, sigma_min, sigma_max, p.centre[0], p.centre[1], true);
  });
}

}  // namespace

extern "C" {

size_t ducc_threads() { return ducc0::adjust_nthreads(0); }

bool ducc_grid_f32(const Problem *problem, const complex<float> *visibilities, float *image,
                   char *message, size_t capacity) {
  return grid(*problem, visibilities, image, message, capacity);
}

bool ducc_grid_f64(const Problem *problem, const complex<double> *visibilities, double *image,
                   char *message, size_t capacity) {
  return grid(*problem, visibilities, image, message, capacity);
}

bool ducc_degrid_f32(const Problem *problem, const float *image, complex<float> *visibilities,
                     char *message, size_t capacity) {
  return degrid(*problem, image, visibilities, message, capacity);
}

bool ducc_degrid_f64(const Problem *problem, const double *image, complex<double> *visibilities,
                     char *message, size_t capacity) {
  return degrid(*problem, image, visibilities, message, capacity);
}

}  // extern "C"
