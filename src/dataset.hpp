#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace pentimento {

    inline constexpr int kFeatureDim = 512;

    inline constexpr int kTrain = 0;
    inline constexpr int kVal = 1;
    inline constexpr int kTest = 2;

    struct Dataset {
        std::vector<std::string> classes;  
        std::vector<float> features;       
        std::vector<int> labels;          
        std::vector<int> splits;           
        std::size_t rows = 0;
        std::size_t dim = 0;

        const float* row(std::size_t i) const { return features.data() + i * dim; }
        std::size_t count(int split) const;
    };

    std::string merge_style(const std::string& style);

    bool load_dataset(const std::string& csv_path, const std::string& cache_path,
        Dataset& out);

}  