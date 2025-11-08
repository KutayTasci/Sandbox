#include <immintrin.h>
#include <iostream>
#include <chrono>
#include <cstdlib>
#include <cmath>

// A vector addition using standard C++
void vector_add_standard(const float* a, const float* b, float* c, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        c[i] = a[i] + b[i];
    }
}

// A vector addition using AVX intrinsics
void vector_add_avx(const float* a, const float* b, float* c, size_t n) {
    size_t i = 0;
    // Process 8 floats at a time
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(&a[i]);
        __m256 vb = _mm256_loadu_ps(&b[i]);
        __m256 vc = _mm256_add_ps(va, vb);
        _mm256_storeu_ps(&c[i], vc);
    }
    // Handle remaining elements
    for (; i < n; ++i) {
        c[i] = a[i] + b[i];
    }
}

// Vector addition benchmarking function
void benchmark_vector_addition(size_t n) {
    float* a = (float*)aligned_alloc(32, n * sizeof(float));
    float* b = (float*)aligned_alloc(32, n * sizeof(float));
    float* c_standard = (float*)aligned_alloc(32, n * sizeof(float));
    float* c_avx = (float*)aligned_alloc(32, n * sizeof(float)); 
    // Initialize vectors with random values
    for (size_t i = 0; i < n; ++i) {
        a[i] = static_cast<float>(rand()) / RAND_MAX;
        b[i] = static_cast<float>(rand()) / RAND_MAX;
    }
    // Benchmark standard vector addition
    auto start = std::chrono::high_resolution_clock::now();
    vector_add_standard(a, b, c_standard, n);
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> duration_standard = end - start;
    std::cout << "Standard vector addition took: " << duration_standard.count() << " seconds\n";
    // Benchmark AVX vector addition
    start = std::chrono::high_resolution_clock::now();
    vector_add_avx(a, b, c_avx, n);
    end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> duration_avx = end - start;
    std::cout << "AVX vector addition took: " << duration_avx.count() << " seconds\n";
    // Verify correctness
    for (size_t i = 0; i < n; ++i) {
        if (std::fabs(c_standard[i] - c_avx[i]) > 1e-6) {
            std::cerr << "Mismatch at index " << i << ": " << c_standard[i] << " != " << c_avx[i] << "\n";
            break;
        }
    }
    // Free allocated memory
    free(a);
    free(b);
    free(c_standard);
    free(c_avx);
}


void vector_subtract_standard(const float* a, const float* b, float* c, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        c[i] = a[i] - b[i];
    }
}

void vector_subtract_avx(const float* a, const float* b, float* c, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(&a[i]);
        __m256 vb = _mm256_loadu_ps(&b[i]);
        __m256 vc = _mm256_sub_ps(va, vb);
        _mm256_storeu_ps(&c[i], vc);
    }
    for (; i < n; ++i) {
        c[i] = a[i] - b[i];
    }
}

void benchmark_vector_subtraction(size_t n) {
    float* a = (float*)aligned_alloc(32, n * sizeof(float));
    float* b = (float*)aligned_alloc(32, n * sizeof(float));
    float* c_standard = (float*)aligned_alloc(32, n * sizeof(float));
    float* c_avx = (float*)aligned_alloc(32, n * sizeof(float)); 
    for (size_t i = 0; i < n; ++i) {
        a[i] = static_cast<float>(rand()) / RAND_MAX;
        b[i] = static_cast<float>(rand()) / RAND_MAX;
    }
    auto start = std::chrono::high_resolution_clock::now();
    vector_subtract_standard(a, b, c_standard, n);
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> duration_standard = end - start;
    std::cout << "Standard vector subtraction took: " << duration_standard.count() << " seconds\n";
    start = std::chrono::high_resolution_clock::now();
    vector_subtract_avx(a, b, c_avx, n);
    end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> duration_avx = end - start;
    std::cout << "AVX vector subtraction took: " << duration_avx.count() << " seconds\n";
    for (size_t i = 0; i < n; ++i) {
        if (std::fabs(c_standard[i] - c_avx[i]) > 1e-6) {
            std::cerr << "Mismatch at index " << i << ": " << c_standard[i] << " != " << c_avx[i] << "\n";
            break;
        }
    }
    free(a);
    free(b);
    free(c_standard);
    free(c_avx);
}

int main() {
    const size_t vector_size = 1 << 27;  // 16 MB
    //benchmark_vector_addition(vector_size);
    benchmark_vector_subtraction(vector_size);
    return 0;
}
