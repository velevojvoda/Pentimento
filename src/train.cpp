#include "train.hpp"
#include "image.hpp"
#include "dataset.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

namespace pentimento {

    namespace {

        void softmax(std::vector<float>& v) {
            const float max_v = *std::max_element(v.begin(), v.end());
            float sum = 0.0f;
            for (float& x : v) {
                x = std::exp(x - max_v);
                sum += x;
            }
            for (float& x : v) x /= sum;
        }

        struct Head {
            std::vector<float> w;  
            std::vector<float> b; 
            std::size_t classes = 0;
            std::size_t dim = 0;

            void init(std::size_t k, std::size_t d) {
                classes = k;
                dim = d;

                w.assign(k * d, 0.0f);
                b.assign(k, 0.0f);
            }

            void predict(const float* z, std::vector<float>& probs) const {
                probs.resize(classes);
                for (std::size_t k = 0; k < classes; ++k) {
                    const float* row = w.data() + k * dim;
                    float sum = b[k];
                    for (std::size_t j = 0; j < dim; ++j) sum += row[j] * z[j];
                    probs[k] = sum;
                }
                softmax(probs);
            }
        };

        std::vector<std::size_t> indices_of(const Dataset& ds, int split) {
            std::vector<std::size_t> out;
            for (std::size_t i = 0; i < ds.rows; ++i) {
                if (ds.splits[i] == split) out.push_back(i);
            }
            return out;
        }

        double accuracy(const Head& head, const Dataset& ds,
            const std::vector<std::size_t>& idx) {
            if (idx.empty()) return 0.0;
            std::vector<float> probs;
            std::size_t correct = 0;
            for (const std::size_t i : idx) {
                head.predict(ds.row(i), probs);
                const auto best = std::max_element(probs.begin(), probs.end()) - probs.begin();
                if (static_cast<int>(best) == ds.labels[i]) ++correct;
            }
            return static_cast<double>(correct) / idx.size();
        }

        std::vector<float> class_weights(const Dataset& ds,
            const std::vector<std::size_t>& train,
            bool enabled) {
            std::vector<float> weights(ds.classes.size(), 1.0f);
            if (!enabled) return weights;

            std::vector<std::size_t> counts(ds.classes.size(), 0);
            for (const std::size_t i : train) counts[ds.labels[i]]++;

            const double total = static_cast<double>(train.size());
            const double k = static_cast<double>(ds.classes.size());
            for (std::size_t c = 0; c < weights.size(); ++c) {
                if (counts[c] > 0) weights[c] = static_cast<float>(total / (k * counts[c]));
            }
            return weights;
        }

        bool save_head(const std::filesystem::path& path, const Head& head) {
            std::ofstream out(path, std::ios::binary);
            if (!out) return false;

            const char magic[4] = { 'P', 'N', 'T', '1' };
            const std::int32_t k = static_cast<std::int32_t>(head.classes);
            const std::int32_t d = static_cast<std::int32_t>(head.dim);

            out.write(magic, 4);
            out.write(reinterpret_cast<const char*>(&k), sizeof(k));
            out.write(reinterpret_cast<const char*>(&d), sizeof(d));
            out.write(reinterpret_cast<const char*>(head.w.data()),
                static_cast<std::streamsize>(head.w.size() * sizeof(float)));
            out.write(reinterpret_cast<const char*>(head.b.data()),
                static_cast<std::streamsize>(head.b.size() * sizeof(float)));
            return static_cast<bool>(out);
        }

        bool save_labels(const std::filesystem::path& path,
            const std::vector<std::string>& classes) {
            std::ofstream out(path);
            if (!out) return false;

            out << std::setprecision(9);

            out << "{\n  \"image_size\": " << kImageSize
                << ",\n  \"mean\": [" << kMean[0] << ", " << kMean[1] << ", " << kMean[2]
                << "],\n  \"std\": [" << kStd[0] << ", " << kStd[1] << ", " << kStd[2]
                << "],\n  \"normalize_embedding\": true"
                << ",\n  \"dim\": " << kFeatureDim << ",\n  \"classes\": [\n";
            for (std::size_t i = 0; i < classes.size(); ++i) {
                out << "    \"" << classes[i] << "\"" << (i + 1 < classes.size() ? "," : "") << "\n";
            }
            out << "  ]\n}\n";
            return static_cast<bool>(out);
        }

    }  

    int run_train(const TrainConfig& cfg) {
        Dataset ds;
        if (!load_dataset(cfg.csv_path, cfg.cache_path, ds)) return 1;

        const std::vector<std::size_t> train = indices_of(ds, kTrain);
        const std::vector<std::size_t> val = indices_of(ds, kVal);
        const std::vector<float> weights = class_weights(ds, train, cfg.balance_classes);

        std::cout << ds.classes.size() << " classes, " << train.size() << " train, "
            << val.size() << " val\n";

        Head head;
        head.init(ds.classes.size(), ds.dim);

        Head best = head;
        double best_acc = 0.0;
        int best_epoch = 0;

        std::vector<std::size_t> order = train;
        std::mt19937 rng(cfg.seed);

        std::vector<float> grad_w(head.w.size());
        std::vector<float> grad_b(head.b.size());
        std::vector<float> probs;

        for (int epoch = 1; epoch <= cfg.epochs; ++epoch) {
            std::shuffle(order.begin(), order.end(), rng);

            double epoch_loss = 0.0;
            double weight_sum = 0.0;

            for (std::size_t start = 0; start < order.size();
                start += static_cast<std::size_t>(cfg.batch_size)) {
                const std::size_t stop =
                    std::min(order.size(), start + static_cast<std::size_t>(cfg.batch_size));

                std::fill(grad_w.begin(), grad_w.end(), 0.0f);
                std::fill(grad_b.begin(), grad_b.end(), 0.0f);
                double batch_weight = 0.0;

                for (std::size_t n = start; n < stop; ++n) {
                    const std::size_t i = order[n];
                    const float* z = ds.row(i);
                    const int y = ds.labels[i];
                    const float weight = weights[y];

                    head.predict(z, probs);

                    epoch_loss -= weight * std::log(std::max(probs[y], 1e-12f));
                    batch_weight += weight;
                    weight_sum += weight;

                    for (std::size_t k = 0; k < head.classes; ++k) {
                        const float g = weight * (probs[k] - (static_cast<int>(k) == y ? 1.0f : 0.0f));
                        if (g == 0.0f) continue;
                        float* row = grad_w.data() + k * head.dim;
                        for (std::size_t j = 0; j < head.dim; ++j) row[j] += g * z[j];
                        grad_b[k] += g;
                    }
                }

                if (batch_weight <= 0.0) continue;
                const float step = cfg.learning_rate / static_cast<float>(batch_weight);

                for (std::size_t t = 0; t < head.w.size(); ++t) {
                    head.w[t] -= step * grad_w[t] + cfg.learning_rate * cfg.weight_decay * head.w[t];
                }
                for (std::size_t t = 0; t < head.b.size(); ++t) head.b[t] -= step * grad_b[t];
            }

            const double val_acc = accuracy(head, ds, val);
            if (val_acc > best_acc) {
                best_acc = val_acc;
                best = head;
                best_epoch = epoch;
            }

            std::cout << "epoch " << std::setw(3) << epoch
                << "   loss " << std::fixed << std::setprecision(4)
                << epoch_loss / weight_sum
                << "   val " << std::setprecision(2) << 100.0 * val_acc << "%"
                << (val_acc >= best_acc ? "  *" : "") << "\n";
        }

        std::filesystem::create_directories(cfg.out_dir);
        const std::filesystem::path dir(cfg.out_dir);
        if (!save_head(dir / "head.bin", best) || !save_labels(dir / "labels.json", ds.classes)) {
            std::cerr << "cannot write model files\n";
            return 1;
        }

        std::cout << "\nbest val " << std::setprecision(2) << 100.0 * best_acc
            << "% at epoch " << best_epoch << ", saved to " << cfg.out_dir << "\n";
        return 0;
    }

}  