#include <strata/kernels/nemochonk_moe.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

using namespace strata::nemochonk;

int main() {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    std::cout << q.get_device().get_info<sycl::info::device::name>() << std::endl;
    MoeShape shape{32,32,32,32,12};
    std::vector<void*> buffers;
    auto alloc = [&](size_t n) {
        float* p = sycl::malloc_shared<float>(n,q);
        if (!p) throw std::bad_alloc();
        std::fill_n(p,n,0.f);
        buffers.push_back(p);
        return p;
    };
    auto gate = alloc(32*12), bias = alloc(12), identity = alloc(1024), norm = alloc(32);
    auto before = alloc(32), after = alloc(32), out = alloc(32);
    auto scratch = alloc(moe_scratch_floats(shape));
    auto routes = sycl::malloc_shared<Routes>(1,q);
    auto pairs = sycl::malloc_shared<ExpertMatrices>(10,q);
    auto packed = sycl::malloc_shared<uint8_t>(32*17*11,q);
    if (!routes || !pairs || !packed) throw std::bad_alloc();
    std::fill_n(packed,32*17*11,0);
    for (int i=0;i<32;++i) {
        identity[i*33] = 1;
        norm[i] = 1;
        before[i] = (i-10)*.25f;
        after[i] = (16-i)*2.f;
        for (int m=0;m<11;++m) {
            // Diagonal MXFP4 matrices. Alternate sign on the down projection.
            auto row = packed+(m*32+i)*17;
            row[0] = m == 10 ? 127 : 126 + m%3;
            row[1+i%16] = (m != 10 && i%2 ? 10 : 2) << (i>=16 ? 4 : 0);
        }
    }
    for (int e=0;e<12;++e) gate[e*32+14] = e*.1f;
    bias[0] = .4f;
    MoeWeights weights{gate,bias,identity,identity,norm,identity,identity};
    int errors = 0;
    for (bool score : {true,false}) {
        shape.score_bias = score;
        auto stage = [&](Routes selected) {
            for (int i=0;i<10;++i) {
                const int expected = score ? (i ? 12-i : 0) : (i==7 ? 0 : i>7 ? 12-i : 11-i);
                errors += selected.id[i] != expected;
                pairs[i] = {packed+10*32*17, packed+i*32*17};
            }
            return pairs;
        };
        shortcut_moe(q,shape,weights,before,after,scratch,routes,stage,out).wait_and_throw();
        double total = 0, weighted = 0;
        for (int i=0;i<10;++i) {
            double prob = 1/(1+std::exp(-routes->id[i]*.1));
            total += prob;
            weighted += prob*std::ldexp(1.,i%3-1);
        }
        auto act = [](double x) {
            double a = 16*std::tanh(std::max(x,0.)/16);
            return a*a;
        };
        double squares = 0, ref[32];
        for (int i=0;i<32;++i) {
            ref[i] = act(before[i])*weighted*3.16/total*(i%2 ? -1 : 1);
            squares += ref[i]*ref[i];
        }
        for (int i=0;i<32;++i) {
            double y = act(after[i])+ref[i]/std::sqrt(squares/32+1e-5);
            errors += !(std::abs(y-out[i]) < 1e-4);
        }
    }
    for (auto p : buffers) sycl::free(p,q);
    sycl::free(routes,q);
    sycl::free(pairs,q);
    sycl::free(packed,q);
    std::cout << errors << " mismatches\n";
    return errors != 0;
}
