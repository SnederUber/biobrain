#pragma once

#include <cstddef>
#include <map>
#include <string>
#include <vector>

namespace bio {

struct FeedItem {
    std::string id;
    std::string title;
    std::string domain;
    std::string url;
    std::string topic;
    std::string extract;
    std::string fetched;
    int words = 0;
    int reading_s = 0;
    std::vector<std::string> terms;
};

struct WeatherDay {
    std::string date;
    float tmax = 18.0f;
    float tmin = 9.0f;
    float precip = 0.0f;
};

struct Weather {
    bool valid = false;
    std::string city;
    float t_now = 15.0f;
    float humidity = 55.0f;
    int code = 0;
    std::vector<WeatherDay> days;
};

struct Feed {
    std::vector<FeedItem> items;
    Weather weather;
    std::map<std::string, double> idf;
    size_t rejected_slop = 0;
    std::string loaded_from;

    bool load(const std::string& dir, std::string& err);
    bool load_file(const std::string& path, std::string& err);
    bool load_weather(const std::string& path);
    bool load_weather_json(const std::string& text);
    static bool is_brainrot(const std::string& text);
    static std::vector<std::string> tokenize(const std::string& text);
    std::vector<size_t> retrieve(const std::vector<std::string>& q, size_t k, std::vector<float>* scores = nullptr) const;
    const WeatherDay* weather_for(const std::string& iso_date) const;
    float climate_temp(const std::string& iso_date) const;
    float temp_for(const std::string& iso_date) const;
    float precip_for(const std::string& iso_date) const;
    void build_idf();
};

}
