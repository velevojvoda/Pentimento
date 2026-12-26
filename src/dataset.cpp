#include "dataset.hpp"
#include "csv.hpp"

#include <system_error>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>

namespace pentimento {
	std::string merge_style(const std::string& style) {
		// Some sub-styles have too few examples to train on or measure reliably.
		if (style == "Analytical_Cubism" || style == "Synthetic_Cubism") return "Cubism";
		if (style == "Action_painting") return "Abstract_Expressionism";
		if (style == "Pointillism") return "Post_Impressionism";
		return style;
	}

	std::size_t Dataset::count(int split) const {
		return static_cast<std::size_t>(std::count(splits.begin(), splits.end(), split));
	}

	namespace {
		int split_id(const std::string& name) {
			if (name == "train") return kTrain;
			if (name == "val") return kVal;
			if (name == "test") return kTest;
			return -1;
		}

	}

	bool load_dataset(const std::string& csv_path, const std::string& cache_path, Dataset& out) {
		std::ifstream csv(csv_path, std::ios::binary);
		if (!csv) {
			std::cerr << "Failed to open CSV file: " << csv_path << std::endl;
			return false;
		}

		CsvReader reader(csv);
		const int style_col = reader.column("style");
		const int split_col = reader.column("split");
		if (style_col < 0 || split_col < 0) {
			std::cerr << "CSV file missing required columns: " << csv_path << std::endl;
			return false;
		}

		std::vector<std::string> styles;
		std::vector<int> splits;
		std::vector<std::string> row;
		while (reader.next(row)) {
			if (row.size() != reader.header().size()) {
				std::cerr << "malformed csv row " << reader.record_count() << "\n";
				return false;
			}
			styles.push_back(merge_style(row[style_col]));
			splits.push_back(split_id(row[split_col]));
		}

		const std::size_t rows = styles.size();
		const std::size_t row_bytes = kFeatureDim * sizeof(float);
		std::error_code ec;
		const auto cache_size = std::filesystem::file_size(cache_path, ec);
		if (ec) {
			std::cerr << "cannot read cache file: " << cache_path << "\n";
			return false;
		}
		if (cache_size != rows * row_bytes) {
			std::cerr << "cache file size mismatch: " << cache_path << "\n";
			return false;
		}

		const std::set<std::string> unique(styles.begin(), styles.end());
		out.classes.assign(unique.begin(), unique.end());
		std::map<std::string, int> class_id;
		for (std::size_t i = 0; i < out.classes.size(); ++i) {
			class_id[out.classes[i]] = static_cast<int>(i);
		}

		std::ifstream cache(cache_path, std::ios::binary);
		if (!cache) {
			std::cerr << "Failed to open cache file: " << cache_path << std::endl;
			return false;
		}

		out.dim = kFeatureDim;
		out.features.clear();
		out.labels.clear();
		out.splits.clear();
		out.features.reserve(rows * kFeatureDim);

		std::vector<float> vec(kFeatureDim);
		std::size_t dropped = 0;

		for (std::size_t i = 0; i < rows; ++i) {
			cache.read(reinterpret_cast<char*>(vec.data()), static_cast<std::streamsize>(row_bytes));
			double sum_sq = 0.0;

			for (const float v : vec) {
				sum_sq += static_cast<double>(v) * static_cast<double>(v);
			}
			if (sum_sq == 0.0 || splits[i] < 0) {
				++dropped;
				continue;
			}
			const float inv_norm = static_cast<float>(1.0 / std::sqrt(sum_sq));
			for (const float v : vec) {
				out.features.push_back(v * inv_norm);
			}
			out.labels.push_back(class_id[styles[i]]);
			out.splits.push_back(splits[i]);
		}
		out.rows = out.labels.size();
		if (dropped > 0) {
			std::cerr << "Dropped " << dropped << " rows due to zero features or invalid split\n";
		}
		return true;
	}
}