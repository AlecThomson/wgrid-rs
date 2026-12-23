// C interface to the w-towers gridder of ska-sdp-func. Mirrors the declarations in src/lib.rs.

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "ska-sdp-func/fourier_transforms/sdp_fft_padded_size.h"
#include "ska-sdp-func/grid_data/sdp_grid_wstack_wtower.h"
#include "ska-sdp-func/grid_data/sdp_gridder_utils.h"
#include "ska-sdp-func/utility/sdp_mem.h"

namespace {

using std::complex;

struct Problem {
  const double *uvw;
  size_t rows;
  size_t channels;
  double first_frequency;
  double frequency_step;
  size_t size[2];
  double pixel_size[2];
  double centre[2];
  size_t subgrid_size;
  size_t support;
  size_t tower_height;
  double padding;
};

using Memory = std::unique_ptr<sdp_Mem, decltype(&sdp_mem_free)>;

template <typename T>
constexpr sdp_MemType type_of = sizeof(T) == sizeof(double) ? SDP_MEM_DOUBLE : SDP_MEM_FLOAT;
template <typename T>
constexpr sdp_MemType type_of<complex<T>> =
    sizeof(T) == sizeof(double) ? SDP_MEM_COMPLEX_DOUBLE : SDP_MEM_COMPLEX_FLOAT;

template <typename T>
Memory wrap(const T *data, size_t rows, size_t columns, sdp_Error *status) {
  const int64_t shape[] = {static_cast<int64_t>(rows), static_cast<int64_t>(columns)};
  return {sdp_mem_create_wrapper(const_cast<T *>(data), type_of<T>, SDP_MEM_CPU, 2, shape, nullptr,
                                 status),
          &sdp_mem_free};
}

// These are the values that WSClean uses.
constexpr int kernel_oversampling = 32768;
constexpr double subgrid_fraction = 2.0 / 3.0;

// Chooses the remaining parameters like WSClean's interface to this gridder, except for the height
// of the towers. The library can choose it too, but sometimes too high for the subgrids.
class Setup {
 public:
  explicit Setup(const Problem &problem) : problem_(problem) {
    double fov[2];
    double theta[2];
    for (int axis = 0; axis < 2; ++axis) {
      const size_t size = problem.size[axis];
      padded_[axis] = 2 * sdp_fft_padded_size(static_cast<int>(size / 2), problem.padding);
      fov[axis] = size * problem.pixel_size[axis];
      theta[axis] = padded_[axis] * problem.pixel_size[axis];
    }
    projection_.size_l = padded_[0];
    projection_.size_m = padded_[1];
    projection_.theta_l = theta[0];
    projection_.theta_m = theta[1];
    projection_.shift_l = problem.centre[0];
    projection_.shift_m = problem.centre[1];
    projection_.shift_n = sdp_gridder_determine_n_shift(projection_, fov[0], fov[1]);
    w_step_ = sdp_gridder_determine_w_step(projection_, fov[0], fov[1], 1 / problem.padding);
  }

  template <typename T>
  void grid(const complex<T> *visibilities, T *image, sdp_Error *status) const {
    std::vector<T> padded(padded_[0] * padded_[1]);
    const Memory uvw = wrap(problem_.uvw, problem_.rows, 3, status);
    const Memory vis = wrap(visibilities, problem_.rows, problem_.channels, status);
    const Memory output = wrap(padded.data(), padded_[0], padded_[1], status);
    sdp_grid_wstack_wtower_grid_all(
        vis.get(), problem_.first_frequency, problem_.frequency_step, uvw.get(), projection_,
        problem_.subgrid_size, w_step_, problem_.support, kernel_oversampling, problem_.support,
        kernel_oversampling, subgrid_fraction, problem_.tower_height, 0, output.get(), 1, status);
    for (size_t row = 0; row < problem_.size[0]; ++row) {
      std::copy_n(&padded[index(row)], problem_.size[1], image + row * problem_.size[1]);
    }
  }

  template <typename T>
  void degrid(const T *image, complex<T> *visibilities, sdp_Error *status) const {
    std::vector<T> padded(padded_[0] * padded_[1]);
    for (size_t row = 0; row < problem_.size[0]; ++row) {
      std::copy_n(image + row * problem_.size[1], problem_.size[1], &padded[index(row)]);
    }
    const Memory uvw = wrap(problem_.uvw, problem_.rows, 3, status);
    const Memory input = wrap(padded.data(), padded_[0], padded_[1], status);
    const Memory vis = wrap(visibilities, problem_.rows, problem_.channels, status);
    sdp_grid_wstack_wtower_degrid_all(
        input.get(), projection_, problem_.first_frequency, problem_.frequency_step, uvw.get(),
        problem_.subgrid_size, w_step_, problem_.support, kernel_oversampling, problem_.support,
        kernel_oversampling, subgrid_fraction, problem_.tower_height, 0, vis.get(), 1, status);
  }

 private:
  // Position of the first pixel of an image row in the padded image.
  size_t index(size_t row) const {
    const size_t rows = padded_[0] / 2 - problem_.size[0] / 2;
    const size_t columns = padded_[1] / 2 - problem_.size[1] / 2;
    return (rows + row) * padded_[1] + columns;
  }

  const Problem &problem_;
  size_t padded_[2];
  sdp_GridProjection projection_{};
  double w_step_;
};

template <typename T>
int grid(const Problem &problem, const complex<T> *visibilities, T *image) {
  sdp_Error status = SDP_SUCCESS;
  Setup(problem).grid(visibilities, image, &status);
  return status;
}

template <typename T>
int degrid(const Problem &problem, const T *image, complex<T> *visibilities) {
  sdp_Error status = SDP_SUCCESS;
  Setup(problem).degrid(image, visibilities, &status);
  return status;
}

}  // namespace

extern "C" {

int wtowers_grid_f32(const Problem *problem, const complex<float> *visibilities, float *image) {
  return grid(*problem, visibilities, image);
}

int wtowers_grid_f64(const Problem *problem, const complex<double> *visibilities, double *image) {
  return grid(*problem, visibilities, image);
}

int wtowers_degrid_f32(const Problem *problem, const float *image, complex<float> *visibilities) {
  return degrid(*problem, image, visibilities);
}

int wtowers_degrid_f64(const Problem *problem, const double *image,
                       complex<double> *visibilities) {
  return degrid(*problem, image, visibilities);
}

}  // extern "C"
