#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace bio {

class TinyNet {
public:
    enum OutKind { Linear = 0, Softmax = 1, Tanh = 2 };
    std::vector<int> dims;
    int out_kind = Linear;
    struct Layer {
        int n_in = 0, n_out = 0;
        std::vector<float> W, b, gW, gb, mW, vW, mb, vb;
    };
    std::vector<Layer> layers;
    std::vector<std::vector<float>> acts;
    int step_count = 0;

    void init(const std::vector<int>& layer_dims, int output_kind, uint64_t seed, float init_scale = 0.0f);
    const std::vector<float>& forward(const std::vector<float>& x);
    std::vector<float> eval(const std::vector<float>& x) const;
    float train_mse(const std::vector<float>& x, const std::vector<float>& target, float lr);
    float train_value(const std::vector<float>& x, float target, float lr);
    float train_policy(const std::vector<float>& x, int action, float advantage, float lr, float ent_coef = 0.0f);
    float policy_entropy(const std::vector<float>& probs) const;
    float param_norm() const;
    std::string save() const;
    bool load(const std::string& text);
    int n_params() const;

private:
    void backward_from_out_grad(const std::vector<float>& dz, float lr);
    int out_dim() const { return layers.empty() ? 0 : layers.back().n_out; }
    float activate(const std::vector<float>& z, std::vector<float>& a, int l) const;
    void softmax(const std::vector<float>& z, std::vector<float>& a) const;
};

}
