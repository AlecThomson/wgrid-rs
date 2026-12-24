/* Gridding and degridding of radio interferometric visibilities.
 *
 * A visibility at (u, v, w) wavelengths and a pixel at direction cosines (l, m) are related by the
 * phase 2π (u l + v m − w (n − 1)), with n = √(1 − l² − m²). Gridding applies exp(+i phase) and
 * degridding applies exp(−i phase).
 *
 * Visibilities are stored row by row, with frequency varying fastest. Images are stored with m
 * varying fastest.
 */

#ifndef WGRIDRS_H
#define WGRIDRS_H

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Have the memory layout of the complex types of C and C++. */
typedef struct {
  float re, im;
} wgridrs_complex_f32;

typedef struct {
  double re, im;
} wgridrs_complex_f64;

/* Coordinates of the visibilities.
 *
 * Initialise it with {0}, because later versions may add members. The same goes for
 * wgridrs_image. */
typedef struct {
  /* Baseline coordinates in metres, three for each row. */
  const double *uvw;
  size_t rows;

  /* Channel frequencies in Hz, sorted in either direction. */
  const double *frequencies;
  size_t channels;

  /* For rows that differ in their channels, as after baseline-dependent averaging. If band_of_row
   * is not null, it gives the index of a band for each row, and `frequencies` holds the bands one
   * after another. Band i has band_sizes[i] channels. */
  const size_t *band_of_row;
  const size_t *band_sizes;
  size_t bands;

  /* Negates u, v or w, for data with other sign conventions. */
  bool flip[3];
} wgridrs_baselines;

/* Position of the image pixels on the sky. */
typedef struct {
  /* Number of pixels along l and m. Must be even. */
  size_t size[2];

  /* Pixel size along l and m, in direction cosines. */
  double pixel_size[2];

  /* Direction cosines of the pixel at size / 2. */
  double centre[2];
} wgridrs_image;

/* Accuracy and selection of the visibilities.
 *
 * Start from wgridrs_options_default(). */
typedef struct {
  /* Accounts for the curvature of the sky. Otherwise assumes n = 1. Default: true. */
  bool correct_w;

  /* Divides the image by n, and sets pixels beyond the horizon to zero. Has no effect unless
   * correct_w is true. Default: false. */
  bool divide_by_n;

  /* Relative accuracy, as the root mean square error over the result. Default: 1e-4. */
  double epsilon;

  /* Limits to the ratio of grid to image size. Lower values save memory. Default: 1.1 and 2.6. */
  double oversampling[2];

  /* If not null, only visibilities whose entry is true are used. */
  const bool *mask;

  /* Number of threads, or zero for one per processor. Default: zero. */
  size_t threads;
} wgridrs_options;

wgridrs_options wgridrs_options_default(void);

/* Everything that does not depend on the visibilities or the image.
 *
 * A plan can be used any number of times, in both directions, and from several threads at once. */
typedef struct wgridrs_plan_f32 wgridrs_plan_f32;
typedef struct wgridrs_plan_f64 wgridrs_plan_f64;

/* Makes a plan for calculations in single or double precision.
 *
 * If weights is not null, it has one entry per visibility. Visibilities are multiplied by their
 * weight before gridding and after degridding. Those with zero weight are not used.
 *
 * The arrays in baselines and options, and the weights, must stay valid and unchanged until the
 * plan is freed. Returns null on failure. */
wgridrs_plan_f32 *wgridrs_plan_new_f32(const wgridrs_baselines *baselines,
                                       const wgridrs_image *image, const wgridrs_options *options,
                                       const float *weights);
wgridrs_plan_f64 *wgridrs_plan_new_f64(const wgridrs_baselines *baselines,
                                       const wgridrs_image *image, const wgridrs_options *options,
                                       const double *weights);

/* Describes why the last plan could not be made on this thread. Valid until the next failure. */
const char *wgridrs_last_error(void);

void wgridrs_plan_free_f32(wgridrs_plan_f32 *plan);
void wgridrs_plan_free_f64(wgridrs_plan_f64 *plan);

/* Overwrites image with the dirty image, the sum over all visibilities V of Re(V exp(+i phase)). */
void wgridrs_grid_f32(const wgridrs_plan_f32 *plan, const wgridrs_complex_f32 *visibilities,
                      float *image);
void wgridrs_grid_f64(const wgridrs_plan_f64 *plan, const wgridrs_complex_f64 *visibilities,
                      double *image);

/* Like wgridrs_grid_f32 and wgridrs_grid_f64, but gets the visibilities from a function.
 *
 * It is called once for the index of each visibility that is used, in no particular order and from
 * several threads at once. It must not throw C++ exceptions or call longjmp. */
void wgridrs_grid_from_f32(const wgridrs_plan_f32 *plan,
                           wgridrs_complex_f32 (*visibility)(void *context, size_t index),
                           void *context, float *image);
void wgridrs_grid_from_f64(const wgridrs_plan_f64 *plan,
                           wgridrs_complex_f64 (*visibility)(void *context, size_t index),
                           void *context, double *image);

/* Predicts visibilities, the sum over all pixels I of I exp(−i phase).
 *
 * Leaves visibilities that are not used unchanged. */
void wgridrs_degrid_f32(const wgridrs_plan_f32 *plan, const float *image,
                        wgridrs_complex_f32 *visibilities);
void wgridrs_degrid_f64(const wgridrs_plan_f64 *plan, const double *image,
                        wgridrs_complex_f64 *visibilities);

#ifdef __cplusplus
}
#endif

#endif
