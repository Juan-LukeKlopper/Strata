// Generate inputs with python3 nemochonk_vision_fixture.py <empty directory>.
#include <strata/kernels/nemochonk_vision_loader.hpp>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    sycl::queue queue(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    std::cout << queue.get_device().get_info<sycl::info::device::name>() << '\n';
    auto result = strata::nemochonk::vision::encode_ppm(queue, argv[1], argv[2]);
    if (result.size() != 3*3072) return 1;
    size_t errors = 0;
    for (size_t i = 0; i < result.size(); ++i) {
        // Uniform white patches converge to +1 after RMSNorm. The second
        // projector matrix is identity. The middle token is the row break.
        const double reference = i/3072 == 1 ? -1 : .5*(1+std::erf(1/std::sqrt(2.)));
        errors += !(std::abs(reference-result[i]) < 2e-5);
    }
    std::cout << errors << " mismatches\n";
    return errors != 0;
}
