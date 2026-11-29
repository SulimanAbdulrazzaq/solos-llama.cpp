// The SOLOS operations on the CPU backend (ggml-solos.h): threaded wrappers around the reference kernels.
#pragma once

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_compute_params;

void ggml_compute_forward_solos_mul_mat   (const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_solos_mul_mat_id(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_solos_get_rows  (const struct ggml_compute_params * params, struct ggml_tensor * dst);

// bytes of work buffer a SOLOS node needs with n_tasks threads
size_t ggml_solos_work_size(const struct ggml_tensor * node, int n_tasks);

#ifdef __cplusplus
}
#endif
