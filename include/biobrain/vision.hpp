#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace bio {

struct Image {
    int w = 0;
    int h = 0;
    std::vector<float> r, g, b;
    float lum(int x, int y) const;
    float sat(int x, int y) const;
    float& cr(int x, int y) { return r[size_t(y) * w + x]; }
    float& cg(int x, int y) { return g[size_t(y) * w + x]; }
    float& cb(int x, int y) { return b[size_t(y) * w + x]; }
    float cr(int x, int y) const { return r[size_t(y) * w + x]; }
    float cg(int x, int y) const { return g[size_t(y) * w + x]; }
    float cb(int x, int y) const { return b[size_t(y) * w + x]; }
};

bool load_ppm(const std::string& path, Image& img, std::string& err);
bool save_ppm(const std::string& path, const Image& img, std::string& err);
Image make_image(int w, int h, float r = 0.0f, float g = 0.0f, float b = 0.0f);
Image make_grating(int w, int h, float orient_rad, float sf, float phase, float contrast);
Image make_edge(int w, int h, float orient_rad, float contrast);
Image make_dot(int w, int h, float cx, float cy, float radius, float r, float g, float b);
Image make_noise(int w, int h, uint64_t seed);
Image shift_image(const Image& src, int dx, int dy);
Image resize_image(const Image& src, int w, int h);

struct SceneCanvas {
    Image img;
    SceneCanvas(int w, int h, float bg = 0.12f);
    void rect(int x0, int y0, int x1, int y1, float r, float g, float b);
    void circle(int cx, int cy, int rad, float r, float g, float b);
    void line(int x0, int y0, int x1, int y1, float r, float g, float b, int thick = 1);
    void band(int y0, int y1, float r, float g, float b);
};

struct EyeDataset {
    std::vector<Image> images;
    std::vector<std::string> labels;
    std::vector<std::string> titles;
    std::vector<std::string> files;
    bool load(const std::string& dir, std::string& err);
};

struct VisualParams {
    float arousal = 0.7f;
    float acetylcholine = 0.5f;
    float dopamine = 0.5f;
    int sleep_stage = 0;
    float dt_ms = 100.0f;
    int stereo_shift = 0;
};

struct VisualResult {
    float brightness = 0.0f;
    float contrast = 0.0f;
    float saturation = 0.0f;
    float pupil = 0.6f;
    bool blink = false;
    float ganglion_spikes = 0.0f;
    float iprgc = 0.0f;
    float lgn_gate = 1.0f;
    float lgn_spikes = 0.0f;
    float v1_spikes = 0.0f;
    std::array<float, 8> orient_energy{};
    int pref_orientation = 0;
    float osi = 0.0f;
    float mean_orientation_rad = 0.0f;
    float motion_dx = 0.0f;
    float motion_dy = 0.0f;
    float motion_speed = 0.0f;
    float motion_coherence = 0.0f;
    float depth_disparity = 0.0f;
    float color_dom[3]{0.0f, 0.0f, 0.0f};
    std::string label;
    float confidence = 0.0f;
    float novelty = 1.0f;
    std::vector<std::pair<std::string, float>> top;
    float saccade_x = 0.0f;
    float saccade_y = 0.0f;
    bool saccade = false;
    float salience = 0.0f;
    float v2_contour = 0.0f;
    std::string json() const;
};

class VisualSystem {
public:
    int size = 64;
    int grid = 16;
    int kernel = 9;
    int n_filters = 12;
    std::vector<float> v1_rf;
    std::vector<float> filter_orient;
    std::vector<float> filter_osi;
    std::vector<std::string> it_labels;
    std::vector<std::string> it_ex_labels;
    std::vector<std::vector<float>> it_weights;
    bool trained_v1 = false;
    bool trained_it = false;
    float gaze_x = 0.5f;
    float gaze_y = 0.5f;
    float prev_brightness = 0.5f;
    bool has_prev = false;
    std::vector<float> prev_v1;
    std::vector<float> prev_lgn;

    VisualSystem();
    void init(int image_size, uint64_t seed);
    void train_v1(const std::vector<Image>& images, int patches_per_image, int epochs, uint64_t seed);
    void train_objects(const std::vector<Image>& images, const std::vector<std::string>& labels);
    void train(const EyeDataset& ds);
    std::vector<float> features(const Image& img, const VisualParams& p) const;
    std::vector<float> retina(const Image& img, const VisualParams& p, VisualResult& out) const;
    std::vector<float> lgn(const std::vector<float>& ret, const VisualParams& p, VisualResult& out) const;
    void v1_encode(const std::vector<float>& lgn_img, const VisualParams& p, VisualResult& out, std::vector<float>* energy_map = nullptr) const;
    void streams(const std::vector<float>& lgn_img, const std::vector<float>& v1_energy, const VisualParams& p, VisualResult& out);
    void infer_objects(const std::vector<float>& feat, VisualResult& out) const;
    VisualResult see(const Image& left, const Image* right, const VisualParams& p);
private:
    float contrast_px(const std::vector<float>& img, int x, int y) const;
};

}
