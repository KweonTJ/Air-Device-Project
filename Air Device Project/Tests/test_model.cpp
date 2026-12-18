// TorchScript 모델을 C++(LibTorch)로 불러와 Archive/test 정확도 측정
// 사용법: ./build/Test_Model [config.json] [test 데이터 경로]
#include "AirDevice.h"

#include <filesystem>
#include <iomanip>
#include <iostream>

#ifndef PROJECT_ROOT
#define PROJECT_ROOT "."
#endif

int main(int argc, char** argv) {
    std::string configPath = argc > 1 ? argv[1] : std::string(PROJECT_ROOT) + "/config.json";
    std::string testPath = argc > 2 ? argv[2] : std::string(PROJECT_ROOT) + "/../Archive/test";

    Config cfg = Config::load(configPath);
    std::unique_ptr<GestureRecognizer> recognizer;
    try {
        recognizer = std::make_unique<GestureRecognizer>(cfg);
    } catch (const std::exception& e) {
        std::cerr << "[Error] " << e.what() << "\n";
        return 1;
    }

    int correct = 0, total = 0;
    int cm[6][6] = {};
    for (int cls = 0; cls < 6; ++cls) {
        std::filesystem::path dir = std::filesystem::path(testPath) / std::to_string(cls);
        if (!std::filesystem::is_directory(dir)) {
            std::cerr << "폴더 없음: " << dir << "\n";
            return 1;
        }
        for (const auto& entry : std::filesystem::directory_iterator(dir)) {
            cv::Mat img = cv::imread(entry.path().string());
            if (img.empty()) continue;
            auto p = recognizer->classify(img);
            int pred = static_cast<int>(std::max_element(p.begin(), p.end()) - p.begin());
            cm[cls][pred]++;
            correct += pred == cls;
            ++total;
        }
    }
    if (total == 0) {
        std::cerr << "테스트 이미지가 없습니다.\n";
        return 1;
    }

    double acc = 100.0 * correct / total;
    std::cout << "C++ 테스트 정확도: " << std::fixed << std::setprecision(2) << acc << "% (" << correct << "/"
              << total << ")\n혼동 행렬 (행: 정답, 열: 예측)\n";
    for (auto& row : cm) {
        for (int v : row) std::cout << std::setw(5) << v;
        std::cout << "\n";
    }
    return acc >= 90.0 ? 0 : 1;  // 90% 미만이면 실패
}
