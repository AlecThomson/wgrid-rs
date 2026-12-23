// C++17 interface to wgridrs. See wgridrs.h for the conventions and the members of a problem.

#ifndef WGRIDRS_HPP
#define WGRIDRS_HPP

#include <atomic>
#include <complex>
#include <cstddef>
#include <exception>
#include <memory>
#include <stdexcept>
#include <type_traits>

#include "wgridrs.h"

namespace wgridrs {

struct Problem : wgridrs_problem {
  Problem() : wgridrs_problem(wgridrs_problem_default()) {}
};

namespace internal {

template <typename T>
struct Interface;

template <>
struct Interface<float> {
  using Plan = wgridrs_plan_f32;
  using Complex = wgridrs_complex_f32;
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

}  // namespace internal

// Everything that does not depend on the visibilities or the image. T is float or double.
//
// A plan can be used any number of times, in both directions, and from several threads at once.
template <typename T>
struct Plan {
  std::unique_ptr<typename internal::Interface<T>::Plan, internal::Deleter<T>> handle;
};

// Makes a plan. The arrays in problem and the weights must outlive it and stay unchanged. Throws
// std::invalid_argument if the plan cannot be made.
template <typename T>
Plan<T> plan(const wgridrs_problem &problem, const T *weights = nullptr) {
  Plan<T> result{decltype(Plan<T>::handle)(internal::Interface<T>::create(&problem, weights))};
  if (!result.handle) throw std::invalid_argument(wgridrs_last_error());
  return result;
}

// Overwrites image with the dirty image, the sum over all visibilities V of Re(V exp(+i phase)).
template <typename T>
void grid(const Plan<T> &plan, const std::complex<T> *visibilities, T *image) {
  using Interface = internal::Interface<T>;
  Interface::grid(plan.handle.get(),
                  reinterpret_cast<const typename Interface::Complex *>(visibilities), image);
}

// Like grid(), but gets the visibilities from a function std::complex<T>(size_t index).
//
// It is called once for each visibility that is used, in no particular order and from several
// threads at once. If it throws, the first exception is passed on and the image is not usable.
template <typename T, typename Visibility>
void grid_from(const Plan<T> &plan, Visibility &&visibility, T *image) {
  using Complex = typename internal::Interface<T>::Complex;
  struct Context {
    std::remove_reference_t<Visibility> &visibility;
    std::atomic<bool> failed{false};
    std::exception_ptr exception;
  } context{visibility};
  const auto call = [](void *argument, std::size_t index) -> Complex {
    Context &context = *static_cast<Context *>(argument);
    if (context.failed.load(std::memory_order_relaxed)) return {};
    try {
      const std::complex<T> value = context.visibility(index);
      return {value.real(), value.imag()};
    } catch (...) {
      if (!context.failed.exchange(true)) context.exception = std::current_exception();
      return {};
    }
  };
  internal::Interface<T>::grid_from(plan.handle.get(), call, &context, image);
  if (context.exception) std::rethrow_exception(context.exception);
}

// Predicts visibilities, the sum over all pixels I of I exp(−i phase). Leaves visibilities that are
// not used unchanged.
template <typename T>
void degrid(const Plan<T> &plan, const T *image, std::complex<T> *visibilities) {
  using Interface = internal::Interface<T>;
  Interface::degrid(plan.handle.get(), image,
                    reinterpret_cast<typename Interface::Complex *>(visibilities));
}

}  // namespace wgridrs

#endif
