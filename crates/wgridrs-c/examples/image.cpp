// Predicts the visibilities of one source and images them.

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdio>
#include <vector>
#include <wgridrs.hpp>

int main() {
  constexpr std::size_t kSize = 512;

  // Baselines on a spiral, of up to 3 km.
  std::vector<double> uvw;
  for (int row = 0; row < 1000; ++row) {
    const double length = 3.0 * row;
    uvw.insert(uvw.end(),
               {length * std::cos(2.4 * row), length * std::sin(2.4 * row), 0.1 * length});
  }
  const std::vector<double> frequencies{1.0e9, 1.1e9, 1.2e9, 1.3e9};

  wgridrs::Baselines baselines;
  baselines.uvw = uvw.data();
  baselines.rows = uvw.size() / 3;
  baselines.frequencies = frequencies.data();
  baselines.channels = frequencies.size();
  const double pixel_size = 5.0 / 3600 * 3.14159265358979 / 180;
  const wgridrs::Image geometry({kSize, kSize}, {pixel_size, pixel_size});
  wgridrs::Options options;
  options.epsilon = 1e-4;
  const auto plan = wgridrs::plan<float>(baselines, geometry, options);

  std::vector<float> model(kSize * kSize);
  model[300 * kSize + 200] = 2;
  std::vector<std::complex<float>> visibilities(baselines.rows * baselines.channels);
  wgridrs::degrid(plan, model.data(), visibilities.data());

  std::vector<float> image(kSize * kSize);
  wgridrs::grid(plan, visibilities.data(), image.data());
  for (float &pixel : image) pixel /= visibilities.size();

  std::printf("Flux at the source: %.3f\n", image[300 * kSize + 200]);
}
