// 손 영역 검출 + CNN 제스처 분류
#include "AirDevice.h"

#include <torch/cuda.h>

#include <filesystem>
#include <iostream>

namespace {

cv::Rect toPixels(const cv::Rect2f& r, const cv::Size& s) {
    cv::Rect px(cvRound(r.x * s.width), cvRound(r.y * s.height),
                cvRound(r.width * s.width), cvRound(r.height * s.height));
    return px & cv::Rect(0, 0, s.width, s.height);
}

}  // namespace

// ------------------------------------------------------------------
// Config
// ------------------------------------------------------------------
Config Config::load(const std::string& path) {
    Config c;
    cv::FileStorage fs(path, cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
    if (!fs.isOpened()) {
        std::cerr << "[Config] " << path << " 를 열 수 없어 기본값을 사용합니다.\n";
        return c;
    }
    auto readInt = [](const cv::FileNode& n, int& v) { if (!n.empty()) v = static_cast<int>(n); };
    auto readF = [](const cv::FileNode& n, float& v) { if (!n.empty()) v = static_cast<float>(n); };
    auto readB = [](const cv::FileNode& n, bool& v) { if (!n.empty()) v = static_cast<int>(n) != 0; };
    auto readS = [](const cv::FileNode& n, std::string& v) { if (!n.empty()) v = static_cast<std::string>(n); };

    cv::FileNode cam = fs["camera"], mdl = fs["model"], rec = fs["recognition"], ctl = fs["control"];
    readInt(cam["index"], c.cameraIndex);
    readInt(cam["width"], c.frameWidth);
    readInt(cam["height"], c.frameHeight);
    readInt(cam["fps"], c.fps);
    readB(cam["mirror"], c.mirror);

    readS(mdl["path"], c.modelPath);
    readInt(mdl["input_size"], c.inputSize);
    readB(mdl["use_cuda"], c.useCuda);

    readF(rec["confidence_threshold"], c.confidenceThreshold);
    readInt(rec["stable_frames"], c.stableFrames);
    readF(rec["min_hand_area"], c.minHandArea);
    readB(rec["roi_fallback"], c.roiFallback);
    if (rec["roi"].size() == 4) {
        std::vector<float> v;
        rec["roi"] >> v;
        c.roi = cv::Rect2f(v[0], v[1], v[2], v[3]);
    }
    if (rec["skin_ycrcb_lower"].size() == 3) {
        std::vector<int> v;
        rec["skin_ycrcb_lower"] >> v;
        c.skinLower = cv::Scalar(v[0], v[1], v[2]);
    }
    if (rec["skin_ycrcb_upper"].size() == 3) {
        std::vector<int> v;
        rec["skin_ycrcb_upper"] >> v;
        c.skinUpper = cv::Scalar(v[0], v[1], v[2]);
    }

    readF(ctl["smoothing"], c.smoothing);
    readF(ctl["active_margin"], c.activeMargin);
    readInt(ctl["mode_switch_frames"], c.modeSwitchFrames);
    readInt(ctl["keyboard_idle_timeout_sec"], c.keyboardIdleTimeoutSec);

    // 모델 경로가 상대 경로면 config.json 위치 기준으로 해석
    std::filesystem::path mp(c.modelPath);
    if (mp.is_relative())
        c.modelPath = (std::filesystem::path(path).parent_path() / mp).lexically_normal().string();
    return c;
}

// ------------------------------------------------------------------
// GestureRecognizer
// ------------------------------------------------------------------
GestureRecognizer::GestureRecognizer(const Config& cfg)
    : cfg_(cfg), device_(cfg.useCuda && torch::cuda::is_available() ? torch::kCUDA : torch::kCPU) {
    if (!std::filesystem::exists(cfg.modelPath))
        throw std::runtime_error("모델 파일이 없습니다: " + cfg.modelPath);
    model_ = torch::jit::load(cfg.modelPath, device_);
    model_.eval();
    std::cout << "[Model] " << cfg.modelPath << " 로드 완료 ("
              << (device_.is_cuda() ? "CUDA" : "CPU") << ")\n";
}

cv::Rect GestureRecognizer::roiRect(const cv::Size& s) const { return toPixels(cfg_.roi, s); }

cv::Rect GestureRecognizer::activeRect(const cv::Size& s) const {
    const float m = cfg_.activeMargin;
    cv::Rect2f r(cfg_.roi.x + cfg_.roi.width * m, cfg_.roi.y + cfg_.roi.height * m,
                 cfg_.roi.width * (1 - 2 * m), cfg_.roi.height * (1 - 2 * m));
    return toPixels(r, s);
}

std::vector<float> GestureRecognizer::classify(const cv::Mat& handBgr) {
    cv::Mat rgb, resized;
    cv::cvtColor(handBgr, rgb, cv::COLOR_BGR2RGB);
    cv::resize(rgb, resized, cv::Size(cfg_.inputSize, cfg_.inputSize), 0, 0, cv::INTER_AREA);
    resized.convertTo(resized, CV_32FC3, 1.0 / 255.0);

    torch::NoGradGuard noGrad;
    auto input = torch::from_blob(resized.data, {1, cfg_.inputSize, cfg_.inputSize, 3}, torch::kFloat32)
                     .permute({0, 3, 1, 2})
                     .contiguous()
                     .to(device_);
    auto prob = torch::softmax(model_.forward({input}).toTensor(), 1).to(torch::kCPU).contiguous();
    return std::vector<float>(prob.data_ptr<float>(), prob.data_ptr<float>() + prob.numel());
}

Detection GestureRecognizer::process(const cv::Mat& frame) {
    Detection det;
    const cv::Rect roi = roiRect(frame.size());
    const cv::Rect active = activeRect(frame.size());
    if (roi.area() <= 0) return det;
    cv::Mat roiImg = frame(roi);

    // 1) 피부색 마스크 (YCrCb)
    cv::Mat ycc;
    cv::cvtColor(roiImg, ycc, cv::COLOR_BGR2YCrCb);
    cv::inRange(ycc, cfg_.skinLower, cfg_.skinUpper, mask_);
    cv::morphologyEx(mask_, mask_, cv::MORPH_OPEN, cv::getStructuringElement(cv::MORPH_ELLIPSE, {5, 5}));
    cv::morphologyEx(mask_, mask_, cv::MORPH_CLOSE, cv::getStructuringElement(cv::MORPH_ELLIPSE, {11, 11}));

    // 2) 가장 큰 윤곽선 = 손
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask_, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    int best = -1;
    double bestArea = cfg_.minHandArea * roi.area();
    for (size_t i = 0; i < contours.size(); ++i) {
        double a = cv::contourArea(contours[i]);
        if (a > bestArea) { bestArea = a; best = static_cast<int>(i); }
    }

    cv::Mat crop;
    if (best >= 0) {
        det.handFound = true;
        const auto& hand = contours[best];
        cv::Rect box = cv::boundingRect(hand);

        // 손끝: 윤곽선의 가장 위쪽 점
        cv::Point tip = *std::min_element(hand.begin(), hand.end(),
                                          [](const cv::Point& a, const cv::Point& b) { return a.y < b.y; });
        det.fingertip = tip + roi.tl();
        det.tipNorm = cv::Point2f(
            std::clamp((det.fingertip.x - active.x) / float(std::max(1, active.width)), 0.f, 1.f),
            std::clamp((det.fingertip.y - active.y) / float(std::max(1, active.height)), 0.f, 1.f));

        // 손 영역을 정사각형으로 크롭 (학습 데이터처럼 손이 가운데 오도록)
        int side = static_cast<int>(std::max(box.width, box.height) * 1.15);
        cv::Point c = (box.tl() + box.br()) / 2;
        cv::Rect sq(c.x - side / 2, c.y - side / 2, side, side);
        sq &= cv::Rect(0, 0, roiImg.cols, roiImg.rows);
        det.handBox = sq + roi.tl();
        crop = roiImg(sq);
    } else if (cfg_.roiFallback) {
        crop = roiImg;  // 피부색 검출 실패 시 ROI 전체를 CNN에 입력
    } else {
        return det;
    }

    // 3) CNN 분류
    det.probs = classify(crop);
    auto it = std::max_element(det.probs.begin(), det.probs.end());
    det.confidence = *it;
    det.gesture = det.confidence >= cfg_.confidenceThreshold ? static_cast<int>(it - det.probs.begin()) : -1;
    return det;
}

// ------------------------------------------------------------------
// GestureFilter
// ------------------------------------------------------------------
int GestureFilter::update(int raw, bool& changed) {
    changed = false;
    if (raw == candidate_) {
        ++count_;
    } else {
        candidate_ = raw;
        count_ = 1;
    }
    if (count_ >= need_ && candidate_ != stable_) {
        stable_ = candidate_;
        held_ = 0;
        changed = true;
    }
    ++held_;
    return stable_;
}
