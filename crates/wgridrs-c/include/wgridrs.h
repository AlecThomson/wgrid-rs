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

  /* Negates u, v or w, for data with other sign conventions. Unlike in ducc, this does not affect
   * the image centre. */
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

/* The directions in which A-terms need the responses, as the pixels of a coarse image.
 *
 * It is about 1.25 times as wide as `image`. `extent` is the largest distance on the uv-plane, in
 * wavelengths, by which the responses of two stations spread a visibility. For dishes, it is their
 * diameter. In double precision, a larger value than that allows for higher accuracies. In single
 * precision, the limit is about 5e-5. Returns false on failure. */
bool wgridrs_raster(const wgridrs_image *image, double extent, wgridrs_image *raster);

/* Which correlations a plan with A-terms uses, and which images it has. */
typedef enum {
  /* The diagonal correlations, XX and YY or RR and LL, and the image of Stokes I, their average. */
  WGRIDRS_INTENSITY = 0,
  /* All four correlations, XX, XY, YX and YY, and the images of Stokes I, Q, U and V. Each image
   * has the size of wgridrs_image, and they follow one another. */
  WGRIDRS_FULL = 1
} wgridrs_polarisation;

/* Responses of the stations that depend on direction.
 *
 * A row between the stations p and q measures V = sum over pixels of A_p B A_q^H exp(−i phase),
 * where B = [[I + Q, U + iV], [U − iV, I − Q]]. Plans with A-terms have several visibilities for
 * each row and channel, one after the other: the elements of V that wgridrs_polarisation lists.
 * Weights and masks have an entry for each of them. The images of gridding are averages of
 * correlations, for example I = (XX + YY) / 2.
 *
 * Initialise it with {0}, because later versions may add members. */
typedef struct {
  /* 2 × 2 matrices, with four elements each. Their axes are the set, the station, l and m of
   * wgridrs_raster, the feed, and the polarisation X or Y of the sky. The last one varies fastest.
   * A set can be a time interval, a frequency or a pointing.
   *
   * Those that are missing, for example of stations without data, can be NaN if a mask or weights
   * of zero exclude all correlations that would use them. */
  const wgridrs_complex_f32 *responses;

  /* Number of matrices: sets times stations times pixels of the raster. */
  size_t matrices;

  /* Number of stations in each set. */
  size_t stations;

  /* Index of the set that each row uses. */
  const size_t *set_of_row;

  /* The stations p and q of each row, in either order. */
  const size_t *stations_of_row;

  /* Number of rows, as in the baselines. */
  size_t rows;

  /* The value that was given to wgridrs_raster. */
  double extent;

  wgridrs_polarisation polarisation;
} wgridrs_a_terms;

/* Computes the sum of weights of each pixel for images with A-terms.
 *
 * For WGRIDRS_INTENSITY, this is the sum of weight |A_p A_q^H|^2 over all rows, averaged over the
 * correlations as the image is. Dividing the result of gridding by it gives the intensity, as
 * dividing by the sum of weights does without A-terms. Dividing by its square root instead gives an
 * image with uniform noise. Other packages call this the average beam.
 *
 * For WGRIDRS_FULL, each pixel has a symmetric 4 × 4 matrix, whose rows and columns stand for
 * Stokes I, Q, U and V. The images of gridding are its product with the Stokes parameters on the
 * sky, and solving for these corrects the leakage between them. The result consists of ten images,
 * one after the other: the elements II, IQ, IU, IV, QQ, QU, QV, UU, UV and VV.
 *
 * weight_of_row holds the sum of the weights of each correlation in each row, without the
 * visibilities that are not used. The correlations of a row are next to each other. The results for
 * several sets of rows can be added. This does not need a GPU. Returns false on failure. */
bool wgridrs_weight_image_f32(const wgridrs_image *image, const wgridrs_a_terms *a_terms,
                              const double *weight_of_row, float *weights);
bool wgridrs_weight_image_f64(const wgridrs_image *image, const wgridrs_a_terms *a_terms,
                              const double *weight_of_row, double *weights);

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

  /* Limits to the ratio of grid to image size. Lower values save memory. GPUs have a method that is
   * faster for few visibilities and needs a ratio of 1.25 within the limits. Default: 1.1 and 2.6.
   */
  double oversampling[2];

  /* If not null, only visibilities whose entry is true are used. With A-terms, there is one for
   * each correlation, as in the visibilities. */
  const bool *mask;

  /* Number of threads, or zero for one per processor. Default: zero. */
  size_t threads;

  /* Index of the GPU that runs the transforms, or -1 for the CPU. The library has to be built for
   * this kind of GPU. Default: -1. */
  int gpu;

  /* If not null, the responses of the stations. Default: null. */
  const wgridrs_a_terms *a_terms;
} wgridrs_options;

wgridrs_options wgridrs_options_default(void);

/* Upper bounds to the memory needed, in bytes.
 *
 * They cover a plan and one transform at a time, but not the arrays that the caller provides, nor
 * the memory of a GPU. */
typedef struct {
  /* Memory that does not depend on the number of visibilities. */
  size_t fixed;

  /* Memory for each visibility that is used. */
  size_t per_visibility;
} wgridrs_memory;

/* Estimates the memory of plans in single or double precision, for example to decide how many
 * visibilities to process at once.
 *
 * Ignores the coordinates of the visibilities and assumes the least favourable ones. Most problems
 * need less, especially if they have many channels. A lower limit to the oversampling gives a lower
 * estimate. Returns false on failure. */
bool wgridrs_memory_f32(const wgridrs_image *image, const wgridrs_options *options,
                        wgridrs_memory *memory);
bool wgridrs_memory_f64(const wgridrs_image *image, const wgridrs_options *options,
                        wgridrs_memory *memory);

/* Everything that does not depend on the visibilities or the image.
 *
 * A plan can be used any number of times, in both directions, and from several threads at once. */
typedef struct wgridrs_plan_f32 wgridrs_plan_f32;
typedef struct wgridrs_plan_f64 wgridrs_plan_f64;

/* Makes a plan for calculations in single or double precision.
 *
 * If weights is not null, visibilities are multiplied by their weight before gridding and after
 * degridding. Those with zero weight are not used. With A-terms, there is one for each correlation,
 * as in the visibilities.
 *
 * The arrays in baselines, options and A-terms, and the weights, must stay valid and unchanged
 * until the plan is freed. Returns null on failure. */
wgridrs_plan_f32 *wgridrs_plan_new_f32(const wgridrs_baselines *baselines,
                                       const wgridrs_image *image, const wgridrs_options *options,
                                       const float *weights);
wgridrs_plan_f64 *wgridrs_plan_new_f64(const wgridrs_baselines *baselines,
                                       const wgridrs_image *image, const wgridrs_options *options,
                                       const double *weights);

/* Version of the library, such as "0.1.0". Builds from a git checkout that are not a release add
 * the commit, as in "0.0.0+gabc1234", and ".dirty" if there were uncommitted changes. */
const char *wgridrs_version(void);

/* Describes the last failure on this thread. Valid until the next one. */
const char *wgridrs_last_error(void);

void wgridrs_plan_free_f32(wgridrs_plan_f32 *plan);
void wgridrs_plan_free_f64(wgridrs_plan_f64 *plan);

/* Overwrites image with the dirty image, the sum over all visibilities V of Re(V exp(+i phase)).
 *
 * Takes less time if some visibilities are zero, for example because they are flagged. Returns
 * false on failure, which only happens on a GPU. The image is then not usable. */
bool wgridrs_grid_f32(const wgridrs_plan_f32 *plan, const wgridrs_complex_f32 *visibilities,
                      float *image);
bool wgridrs_grid_f64(const wgridrs_plan_f64 *plan, const wgridrs_complex_f64 *visibilities,
                      double *image);

/* Like wgridrs_grid_f64, but for visibilities in single precision. */
bool wgridrs_grid_mixed(const wgridrs_plan_f64 *plan, const wgridrs_complex_f32 *visibilities,
                        double *image);

/* Consecutive channels of one row. */
typedef struct {
  size_t row;

  /* First channel, within the band of the row. */
  size_t channel;

  /* Index of the first visibility in an array of all visibilities. */
  size_t index;

  /* Number of visibilities: one for each channel, or two or four with A-terms. */
  size_t count;
} wgridrs_run;

/* Like wgridrs_grid_f32 and wgridrs_grid_f64, but gets the visibilities from a function.
 *
 * The function stores the visibilities of a run in an array of run->count elements, which are
 * initially zero. The runs cover each visibility that is used once. They come in no particular
 * order and from several threads at once. The function must not throw C++ exceptions or call
 * longjmp. */
bool wgridrs_grid_from_f32(const wgridrs_plan_f32 *plan,
                           void (*read)(void *context, const wgridrs_run *run,
                                        wgridrs_complex_f32 *visibilities),
                           void *context, float *image);
bool wgridrs_grid_from_f64(const wgridrs_plan_f64 *plan,
                           void (*read)(void *context, const wgridrs_run *run,
                                        wgridrs_complex_f64 *visibilities),
                           void *context, double *image);

/* Predicts visibilities, the sum over all pixels I of I exp(−i phase).
 *
 * Leaves visibilities that are not used unchanged. Returns false on failure, which only happens on
 * a GPU. The visibilities are then not usable. */
bool wgridrs_degrid_f32(const wgridrs_plan_f32 *plan, const float *image,
                        wgridrs_complex_f32 *visibilities);
bool wgridrs_degrid_f64(const wgridrs_plan_f64 *plan, const double *image,
                        wgridrs_complex_f64 *visibilities);

/* Like wgridrs_degrid_f64, but for visibilities in single precision. */
bool wgridrs_degrid_mixed(const wgridrs_plan_f64 *plan, const double *image,
                          wgridrs_complex_f32 *visibilities);

#ifdef __cplusplus
}
#endif

#endif
