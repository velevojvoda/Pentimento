#pragma once

#include <vector>
#include <string>

namespace pentimento {
	
	struct TrainConfig {
		std::string csv_path;
		std::string cache_path;
		std::string out_dir = "models";
		int epochs = 30;
		int batch_size = 256;
		float learning_rate = 1.0f;
		float weight_decay = 1e-4f;
		bool balance_classes = true;
		unsigned seed = 1;
	};

	int run_train(const TrainConfig& config);	

}