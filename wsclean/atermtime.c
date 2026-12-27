// Preloaded into WSClean, this times how long EveryBeam takes to compute A-terms for IDG:
//   gcc -O2 -shared -fPIC -o atermtime.so atermtime.c -ldl
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <time.h>

typedef bool Calculate(void*, void*, double, double, size_t, const double*);

// everybeam::aterms::ATermConfig::Calculate
#define CALCULATE _ZN9everybeam6aterms11ATermConfig9CalculateEPSt7complexIfEddmPKd

#define TEXT(name) #name
#define NAME(name) TEXT(name)

static double seconds;
static long calls, updates;

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + 1e-9 * t.tv_nsec;
}

bool CALCULATE(void* self, void* buffer, double time, double frequency, size_t field, const double* uvw) {
  static Calculate* original;
  if (!original) original = (Calculate*)dlsym(RTLD_NEXT, NAME(CALCULATE));
  const double start = now();
  const bool changed = original(self, buffer, time, frequency, field, uvw);
  seconds += now() - start;
  calls++;
  updates += changed;
  return changed;
}

__attribute__((destructor)) static void report(void) {
  if (calls) fprintf(stderr, "\nA-terms: %.2f s, %ld updates in %ld calls\n", seconds, updates, calls);
}
