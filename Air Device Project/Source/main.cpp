// Air Device Project - 메인 루프
//
// 사용법:
//   ./build/AirDevice                    기본 config.json, 카메라 사용
//   ./build/AirDevice --dry-run          마우스/키보드 이벤트를 보내지 않고 출력만
//   ./build/AirDevice --video file.mp4   카메라 대신 영상 파일 사용
//   ./build/AirDevice --image hand.jpg   이미지 한 장 분류 후 종료
//   ./build/AirDevice --config path.json
#include "AirDevice.h"

#include <iomanip>
#include <iostream>

#ifndef PROJECT_ROOT
#define PROJECT_ROOT "."
#endif

int main(int argc, char** argv) {
    std::string configPath = std::string(PROJECT_ROOT) + "/config.json";
    std::string videoPath, imagePath;
    bool dryRun = false, showMask = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--config" && i + 1 < argc) configPath = argv[++i];
        else if (a == "--video" && i + 1 < argc) videoPath = argv[++i];
        else if (a == "--image" && i + 1 < argc) imagePath = argv[++i];
        else if (a == "--dry-run") dryRun = true;
        else if (a == "--mask") showMask = true;
        else {
            std::cout << "Usage: " << argv[0]
                      << " [--config file] [--video file] [--image file] [--dry-run] [--mask]\n";
            return a == "-h" || a == "--help" ? 0 : 1;
        }
    }

    Config cfg = Config::load(configPath);
    std::unique_ptr<GestureRecognizer> recognizer;
    try {
        recognizer = std::make_unique<GestureRecognizer>(cfg);
    } catch (const std::exception& e) {
        std::cerr << "[Error] " << e.what() << "\n";
        return 1;
    }

    // ---- 이미지 한 장 분류 ----
    if (!imagePath.empty()) {
        cv::Mat img = cv::imread(imagePath);
        if (img.empty()) { std::cerr << "이미지 로드 실패: " << imagePath << "\n"; return 1; }
        auto p = recognizer->classify(img);
        int best = static_cast<int>(std::max_element(p.begin(), p.end()) - p.begin());
        std::cout << "예측: 손가락 " << best << "개 (" << std::fixed << std::setprecision(1) << p[best] * 100
                  << "%)\n";
        return 0;
    }

    // ---- 실시간 모드 ----
    cv::VideoCapture cap;
    if (!videoPath.empty()) {
        cap.open(videoPath);
    } else {
        cap.open(cfg.cameraIndex, cv::CAP_V4L2);
        cap.set(cv::CAP_PROP_FRAME_WIDTH, cfg.frameWidth);
        cap.set(cv::CAP_PROP_FRAME_HEIGHT, cfg.frameHeight);
        cap.set(cv::CAP_PROP_FPS, cfg.fps);
    }
    if (!cap.isOpened()) {
        std::cerr << "[Error] 영상 입력을 열 수 없습니다.\n";
        return 1;
    }

    VirtualInput input(dryRun);
    if (!input.ok()) return 1;
    DeviceController controller(cfg, input);
    GestureFilter filter(cfg.stableFrames);

    std::cout << "Air Device 시작 - 초록 박스 안에 손을 넣으세요. (ESC: 종료)\n"
              << "  마우스 모드: 0 일시정지 | 1 이동 | 2 왼쪽 클릭 | 3 드래그 | 4 오른쪽 클릭 | 5 유지 키보드 모드\n"
              << "  키보드 모드: 0 마우스 모드 | 1 키 선택 | 2 입력 | 3 백스페이스 | 4 스페이스 | 5 유지 마우스 모드\n";

    cv::Mat frame;
    double fps = 0.0;
    auto last = std::chrono::steady_clock::now();
    while (cap.read(frame) && !frame.empty()) {
        if (cfg.mirror && videoPath.empty()) cv::flip(frame, frame, 1);

        Detection det = recognizer->process(frame);
        bool changed = false;
        int stable = filter.update(det.gesture, changed);
        controller.update(det, filter, changed);
        if (changed && stable >= 0)
            std::cout << "[Gesture] " << stable << " -> " << gestureName(controller.mode(), stable) << "\n";

        // ---- 화면 표시 ----
        const cv::Rect roi = recognizer->roiRect(frame.size());
        const cv::Rect active = recognizer->activeRect(frame.size());
        cv::rectangle(frame, roi, cv::Scalar(0, 255, 0), 2);
        cv::rectangle(frame, active, cv::Scalar(0, 120, 0), 1);
        if (det.handFound) {
            cv::rectangle(frame, det.handBox, cv::Scalar(255, 0, 255), 1);
            cv::circle(frame, det.fingertip, 5, cv::Scalar(255, 255, 255), cv::FILLED);
        }
        controller.draw(frame, active);

        auto now = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(now - last).count();
        last = now;
        fps = fps == 0.0 ? 1.0 / dt : fps * 0.9 + 0.1 / dt;
        std::ostringstream info;
        info << "Raw " << (det.gesture >= 0 ? std::to_string(det.gesture) : "-") << " (" << std::fixed
             << std::setprecision(0) << det.confidence * 100 << "%)  Stable "
             << (stable >= 0 ? std::to_string(stable) : "-") << " " << gestureName(controller.mode(), stable)
             << "  " << std::setprecision(1) << fps << " FPS";
        cv::putText(frame, info.str(), {10, 50}, cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(255, 255, 255), 1,
                    cv::LINE_AA);

        cv::imshow("Air Device Project", frame);
        if (showMask && !recognizer->lastMask().empty()) cv::imshow("Hand Mask", recognizer->lastMask());
        if ((cv::waitKey(1) & 0xFF) == 27) break;
    }
    std::cout << "종료합니다.\n";
    return 0;
}
