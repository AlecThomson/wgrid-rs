/* Checks that the interface works from C. test.cpp covers the results in detail. */

#include <complex.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "wgridrs.h"

static void read_ones(void *context, const wgridrs_run *run, wgridrs_complex_f64 *visibilities) {
  size_t i;
  (void)context;
  for (i = 0; i < run->count; ++i) visibilities[i].re = 1.0;
}

int main(void) {
  const double uvw[] = {0.0, 0.0, 0.0, 10.0, -20.0, 5.0};
  const double frequencies[] = {1.0e9, 1.1e9};
  float complex visibilities[4];
  float image[8 * 6] = {0.0f};
  double unit_image[8 * 6];
  wgridrs_memory memory;
  size_t i;

  const wgridrs_baselines baselines = {
      .uvw = uvw, .rows = 2, .frequencies = frequencies, .channels = 2};
  const wgridrs_options options = wgridrs_options_default();
  wgridrs_image geometry = {.size = {8, 6}};
  wgridrs_image raster;
  wgridrs_a_terms a_terms = {0};
  wgridrs_options with_a_terms = options;

  if (strncmp(wgridrs_version(), PACKAGE_VERSION, strlen(PACKAGE_VERSION)) != 0) {
    fprintf(stderr, "has version %s\n", wgridrs_version());
    return 1;
  }
  if (wgridrs_plan_new_f32(&baselines, &geometry, &options, NULL) != NULL ||
      strstr(wgridrs_last_error(), "pixel") == NULL) {
    fprintf(stderr, "accepts pixels without a size\n");
    return 1;
  }
  geometry.pixel_size[0] = geometry.pixel_size[1] = 1e-3;
  if (!wgridrs_memory_f32(&geometry, &options, &memory) || memory.fixed == 0 ||
      memory.per_visibility == 0) {
    fprintf(stderr, "does not estimate memory\n");
    return 1;
  }

  if (wgridrs_raster(&geometry, -1.0, &raster) ||
      strstr(wgridrs_last_error(), "extent -1") == NULL) {
    fprintf(stderr, "accepts a negative extent\n");
    return 1;
  }
  with_a_terms.a_terms = &a_terms;
  a_terms.polarisation = (wgridrs_polarisation)1;
  if (wgridrs_plan_new_f32(&baselines, &geometry, &with_a_terms, NULL) != NULL ||
      strstr(wgridrs_last_error(), "polarisation 1") == NULL) {
    fprintf(stderr, "accepts an unknown polarisation\n");
    return 1;
  }

  /* A source at the phase centre gives the same visibility everywhere. */
  wgridrs_plan_f32 *single = wgridrs_plan_new_f32(&baselines, &geometry, &options, NULL);
  if (single == NULL) {
    fprintf(stderr, "%s\n", wgridrs_last_error());
    return 1;
  }
  image[4 * 6 + 3] = 2.0f;
  wgridrs_degrid_f32(single, image, (wgridrs_complex_f32 *)visibilities);
  wgridrs_plan_free_f32(single);
  for (i = 0; i < 4; ++i) {
    if (cabsf(visibilities[i] - 2.0f) > 1e-3f) {
      fprintf(stderr, "visibility %zu is %g%+gi\n", i, crealf(visibilities[i]),
              cimagf(visibilities[i]));
      return 1;
    }
  }

  wgridrs_plan_f64 *twice = wgridrs_plan_new_f64(&baselines, &geometry, &options, NULL);
  if (twice == NULL) {
    fprintf(stderr, "%s\n", wgridrs_last_error());
    return 1;
  }
  wgridrs_grid_from_f64(twice, read_ones, NULL, unit_image);
  if (fabs(unit_image[4 * 6 + 3] - 4.0) > 1e-3) {
    fprintf(stderr, "central pixel is %g\n", unit_image[4 * 6 + 3]);
    return 1;
  }
  wgridrs_grid_mixed(twice, (const wgridrs_complex_f32 *)visibilities, unit_image);
  wgridrs_plan_free_f64(twice);
  if (fabs(unit_image[4 * 6 + 3] - 8.0) > 1e-2) {
    fprintf(stderr, "central pixel is %g\n", unit_image[4 * 6 + 3]);
    return 1;
  }

  wgridrs_plan_free_f32(NULL);
  return 0;
}
