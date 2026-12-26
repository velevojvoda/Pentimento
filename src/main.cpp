#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>
#include <chrono>
#include <cmath>
#include <onnxruntime_cxx_api.h>
#include <array>
#include <iomanip>
#include "train.hpp"

#include "image.hpp"
#include "clip.hpp"
#include "embed.hpp"
#include "dataset.hpp"


namespace {
#ifdef _WIN32
	std::wstring to_ort_path(const std::string& s) {
		return std::wstring(s.begin(), s.end());
	}
#else 
	std::string to_ort_path(const std::string& s) {
		return s;
	}
#endif

	std::string shape_to_string(const std::vector<int64_t>& shape) {
		std::string out = "[";
		for (std::size_t i = 0; i < shape.size(); ++i) {
			if (i > 0) out += ", ";
			out += shape[i] < 0 ? std::string("?") : std::to_string(shape[i]);	
		}
		return out + "]";
	}

	const char* element_type_name(ONNXTensorElementDataType type) {
		switch (type) {
		case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: return "float32";
		case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: return "float16";
		case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: return "int64";
		case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: return "int32";
		case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8: return "uint8";
			default: return "other";
		}
	}

	void describe(Ort::Session& session, bool inputs) {
		Ort::AllocatorWithDefaultOptions allocator;
		const std::size_t count = inputs ? session.GetInputCount() : session.GetOutputCount();

		std::cout << (inputs ? "Inputs: " : "Outputs: ") << count << "\n";
		for (std::size_t i = 0; i < count; ++i) {
			auto name = inputs ? session.GetInputNameAllocated(i, allocator)
				: session.GetOutputNameAllocated(i, allocator);
			auto info = inputs ? session.GetInputTypeInfo(i)
				: session.GetOutputTypeInfo(i);
			auto tensor = info.GetTensorTypeAndShapeInfo();

			std::cout << "  " << name.get() << "  " << shape_to_string(tensor.GetShape())
				<< "  " << element_type_name(tensor.GetElementType()) << "\n";
		}
	}
}

int cmd_inspect(const char* model_path) {
	try {
		Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "pentimento");
		Ort::SessionOptions options;
		Ort::Session session(env, to_ort_path(model_path).c_str(), options);

		std::cout << "model: " << model_path << "\n";
		describe(session, true);
		describe(session, false);
	}
	catch (const Ort::Exception& e) {
		std::cerr << "onnxruntime error: " << e.what() << "\n";
		return 1;
	}
	return 0;
}

int cmd_imgstat(const char* image_path) {
	std::vector<float> tensor;
	if (!pentimento::load_image_tensor(image_path, tensor)) {
		std::cerr << "cannot read image: " << image_path << "\n";
		return 1;
	}

	const auto [lo, hi] = std::minmax_element(tensor.begin(), tensor.end());
	const double sum = std::accumulate(tensor.begin(), tensor.end(), 0.0);
	const std::size_t expected =
		static_cast<std::size_t>(3) * pentimento::kImageSize * pentimento::kImageSize;

	std::cout << "image: " << image_path << "\n"
		<< "values: " << tensor.size() << "  (expected " << expected << ")\n"
		<< "min: " << *lo << "  max: " << *hi
		<< "  mean: " << sum / tensor.size() << "\n";
	return 0;
}

int cmd_embed1(const char* model_path, const char* image_path) {
	std::vector<float> pixels;
	if (!pentimento::load_image_tensor(image_path, pixels)) {
		std::cerr << "cannot read image: " << image_path << "\n";
		return 1;
	}

	try {
		pentimento::ClipEncoder clip(model_path);

		const auto start = std::chrono::steady_clock::now();
		std::vector<float> embedding;

		clip.encode(pixels.data(), 1, embedding);
		const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
			std::chrono::steady_clock::now() - start).count();

		double sum_sq = 0.0;
		for (const float v : embedding) sum_sq += static_cast<double>(v) * v;
		std::cout << "values: " << embedding.size() << "  in " << ms << " ms\n"
			<< "L2 norm: " << std::sqrt(sum_sq) << "\nfirst 8:";
		for (std::size_t i = 0; i < 8 && i < embedding.size(); ++i) {
			std::cout << " " << embedding[i];
		}
		std::cout << "\n";
	}
	catch (const Ort::Exception& e) {
		std::cerr << "onnxruntime error: " << e.what() << "\n";
		return 1;
	}

	return 0;
}

int cmd_embed(int argc, char** argv) {
	pentimento::EmbedConfig config;
	config.model_path = argv[2];
	config.data_dir = argv[3];
	config.out_path = argv[4];
	if (argc > 5) config.batch_size = std::stoi(argv[5]);
	if (argc > 6) config.threads = std::stoi(argv[6]);

	try {
		return pentimento::run_embed(config);
	}
	catch (const Ort::Exception& e) {
		std::cerr << "\nonnxruntime error: " << e.what() << "\n";
		return 1;
	}
}

int cmd_data(const char* csv_path, const char* cache_path) {
	pentimento::Dataset ds;
	if(!pentimento::load_dataset(csv_path, cache_path, ds)) {
		return 1;
	}
	
	std::cout << ds.rows << " rows, " << ds.dim << " dims, "
		<< ds.classes.size() << " classes\n"
		<< "train " << ds.count(pentimento::kTrain)
		<< " val " << ds.count(pentimento::kVal)
		<< " test " << ds.count(pentimento::kTest) << "\n\n";

	std::vector<std::array<int, 3>> counts(ds.classes.size(), {0, 0, 0});
	for (std::size_t i = 0; i < ds.rows; ++i) {
		counts[ds.labels[i]][ds.splits[i]]++; 
	}

	std::vector<std::size_t> order(ds.classes.size());
	for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
	std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
		const auto& x = counts[a];
		const auto& y = counts[b];
		return x[0] + x[1] + x[2] > y[0] + y[1] + y[2];
		});

	std::cout << std::left << std::setw(30) << "class" << std::right
		<< std::setw(8) << "total" << std::setw(8) << "train"
		<< std::setw(7) << "val" << std::setw(7) << "test" << "\n";
	for (const std::size_t i : order) {
		const auto& c = counts[i];
		std::cout << std::left << std::setw(30) << ds.classes[i] << std::right
			<< std::setw(8) << c[0] + c[1] + c[2] << std::setw(8) << c[0]
			<< std::setw(7) << c[1] << std::setw(7) << c[2] << "\n";
	}
	return 0;
}

int cmd_train(int argc, char** argv) {
	pentimento::TrainConfig cfg;
	cfg.csv_path = argv[2];
	cfg.cache_path = argv[3];

	try {
		for (int i = 4; i + 1 < argc; i += 2) {
			const std::string key = argv[i];
			const std::string value = argv[i + 1];

			if (key == "--out") cfg.out_dir = value;
			else if (key == "--epochs") cfg.epochs = std::stoi(value);
			else if (key == "--batch") cfg.batch_size = std::stoi(value);
			else if (key == "--lr") cfg.learning_rate = std::stof(value);
			else if (key == "--wd") cfg.weight_decay = std::stof(value);
			else if (key == "--balance") cfg.balance_classes = (value != "0");
			else {
				std::cerr << "unknown option: " << key << "\n";
				return 1;
			}
		}
	}
	catch (const std::exception& e) {
		std::cerr << "bad option value: " << e.what() << "\n";
		return 1;
	}

	return pentimento::run_train(cfg);
}

int main(int argc, char** argv) {
	const std::string cmd = argc > 1 ? argv[1] : "";

	if (cmd == "inspect" && argc == 3) return cmd_inspect(argv[2]);
	if (cmd == "imgstat" && argc == 3) return cmd_imgstat(argv[2]);
	if (cmd == "embed1" && argc == 4) return cmd_embed1(argv[2], argv[3]);
	if (cmd == "embed" && argc >= 5) return cmd_embed(argc, argv);
	if (cmd == "data" && argc == 4) return cmd_data(argv[2], argv[3]);
	if (cmd == "train" && argc >= 4) return cmd_train(argc, argv);

	std::cerr << "usage:\n"
		<< "  pentimento inspect <model.onnx>\n"
		<< "  pentimento imgstat <image>\n"
		<< "  pentimento embed1 <model.onnx> <image>\n"
		<< "  pentimento embed <model.onnx> <data_dir> <out.bin> [batch] [threads]\n"
		<< "  pentimento data <csv> <cache.bin>\n"
		<< "  pentimento train <csv> <cache.bin> [--out dir] [--epochs n] "
		"[--batch n] [--lr f] [--wd f] [--balance 0|1]\n";
	return 1;
}
