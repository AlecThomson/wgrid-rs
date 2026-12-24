/* Predicts the visibilities of one source and images them. */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <wgridrs.h>

enum { ROWS = 1000, CHANNELS = 4, SIZE = 512 };

int main(void) {
  /* Baselines on a spiral, of up to 3 km. */
  static double uvw[3 * ROWS];
  for (int row = 0; row < ROWS; ++row) {
    const double length = 3.0 * row;
    uvw[3 * row] = length * cos(2.4 * row);
    uvw[3 * row + 1] = length * sin(2.4 * row);
    uvw[3 * row + 2] = 0.1 * length;
  }
  const double frequencies[CHANNELS] = {1.0e9, 1.1e9, 1.2e9, 1.3e9};

  const double pixel_size = 5.0 / 3600 * 3.14159265358979 / 180;
  const wgridrs_baselines baselines = {
      .uvw = uvw, .rows = ROWS, .frequencies = frequencies, .channels = CHANNELS};
  const wgridrs_image geometry = {.size = {SIZE, SIZE}, .pixel_size = {pixel_size, pixel_size}};
  wgridrs_options options = wgridrs_options_default();
  options.epsilon = 1e-4;

  wgridrs_plan_f32 *plan = wgridrs_plan_new_f32(&baselines, &geometry, &options, NULL);
  if (!plan) {
    fprintf(stderr, "%s\n", wgridrs_last_error());
    return EXIT_FAILURE;
  }

  static float image[SIZE * SIZE];
  static wgridrs_complex_f32 visibilities[ROWS * CHANNELS];
  image[300 * SIZE + 200] = 2;
  wgridrs_degrid_f32(plan, image, visibilities);
  wgridrs_grid_f32(plan, visibilities, image);
  wgridrs_plan_free_f32(plan);

  printf("Flux at the source: %.3f\n", image[300 * SIZE + 200] / (ROWS * CHANNELS));
  return EXIT_SUCCESS;
}
