// Air Device Project
// CNN 손 제스처 인식 기반 가상 마우스/키보드
//
//   GestureRecognizer : 카메라 프레임에서 손 영역 검출 + CNN으로 손가락 개수(0~5) 분류
//   GestureFilter     : 연속 프레임 안정화(디바운스)
//   VirtualInput      : X11/XTest 마우스·키보드 이벤트 생성
//   DeviceController  : 마우스 모드 / 키보드 모드 상태 관리, 제스처 -> 동작 매핑, 화면 표시
#pragma once

#include <chrono>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>
#include <torch/script.h>

// ------------------------------------------------------------------
// 설정 (config.json)
// ------------------------------------------------------------------
struct Config {
    // camera
    int cameraIndex = 0;
    int frameWidth = 640;
    int frameHeight = 480;
    int fps = 30;
    bool mirror = true;

    // model
    std::string modelPath = "Model/gesture_cnn.pt";
    int inputSize = 96;
    bool useCuda = false;

    // recognition
    float confidenceThreshold = 0.45f;
    int stableFrames = 4;
    cv::Rect2f roi{0.45f, 0.08f, 0.50f, 0.84f};  // 손 인식 영역 (정규화 x, y, w, h)
    float minHandArea = 0.03f;                   // ROI 대비 최소 손 면적
    cv::Scalar skinLower{0, 133, 77};            // YCrCb 하한
    cv::Scalar skinUpper{255, 180, 127};         // YCrCb 상한
    bool roiFallback = true;                     // 손 검출 실패 시 ROI 전체를 CNN에 입력

    // control
    float smoothing = 0.35f;        // 커서 지수 평활 계수 (0~1, 클수록 빠르게 반응)
    float activeMargin = 0.12f;     // ROI 가장자리 여백 (커서 매핑 영역)
    int modeSwitchFrames = 12;      // 손가락 5개를 이 프레임 이상 유지하면 모드 전환
    int keyboardIdleTimeoutSec = 60;

    static Config load(const std::string& path);
};

// ------------------------------------------------------------------
// 인식 결과
// ------------------------------------------------------------------
struct Detection {
    int gesture = -1;                 // 0~5, 인식 실패/저신뢰 -1
    float confidence = 0.f;
    std::vector<float> probs;         // 클래스별 확률
    bool handFound = false;           // 피부 영역 검출 성공 여부
    cv::Rect handBox;                 // 프레임 좌표
    cv::Point fingertip{-1, -1};      // 프레임 좌표 (가장 위쪽 점)
    cv::Point2f tipNorm{-1.f, -1.f};  // ROI 활성 영역 기준 0~1
};

class GestureRecognizer {
public:
    explicit GestureRecognizer(const Config& cfg);

    // 프레임 전체 처리: 손 검출 -> 크롭 -> CNN 분류
    Detection process(const cv::Mat& frameBgr);
    // 손 이미지(BGR) 한 장 분류
    std::vector<float> classify(const cv::Mat& handBgr);

    cv::Rect roiRect(const cv::Size& frameSize) const;
    cv::Rect activeRect(const cv::Size& frameSize) const;
    const cv::Mat& lastMask() const { return mask_; }

private:
    const Config& cfg_;
    torch::jit::script::Module model_;
    torch::Device device_;
    cv::Mat mask_;
};

// ------------------------------------------------------------------
// 제스처 안정화: 같은 결과가 N 프레임 연속일 때만 확정
// ------------------------------------------------------------------
class GestureFilter {
public:
    explicit GestureFilter(int stableFrames) : need_(stableFrames) {}
    // 확정 제스처 반환 (-1: 없음). changed: 이번 프레임에 확정값이 바뀌었는지
    int update(int raw, bool& changed);
    int stable() const { return stable_; }
    int heldFrames() const { return held_; }

private:
    int need_;
    int candidate_ = -1, count_ = 0;
    int stable_ = -1, held_ = 0;
};

// ------------------------------------------------------------------
// X11 가상 입력
// ------------------------------------------------------------------
struct _XDisplay;

class VirtualInput {
public:
    explicit VirtualInput(bool dryRun);
    ~VirtualInput();
    bool ok() const { return dryRun_ || display_ != nullptr; }
    cv::Size screenSize() const;

    void moveTo(int x, int y);
    void click(int button);              // 1: 왼쪽, 3: 오른쪽
    void press(int button, bool down);
    void tapKey(const std::string& keysym);  // 예: "a", "space", "BackSpace", "Return"

private:
    _XDisplay* display_ = nullptr;
    bool dryRun_;
};

// ------------------------------------------------------------------
// 모드 관리 + 제스처 -> 동작
// ------------------------------------------------------------------
enum class Mode { Mouse, Keyboard };

class DeviceController {
public:
    DeviceController(const Config& cfg, VirtualInput& input);

    // 확정 제스처와 인식 결과로 마우스/키보드 동작 수행
    void update(const Detection& det, const GestureFilter& filter, bool changed);
    // 상태/키보드 오버레이를 프레임에 표시
    void draw(cv::Mat& frame, const cv::Rect& activeArea) const;
    Mode mode() const { return mode_; }

private:
    struct Key { std::string label, keysym; cv::Rect2f rect; };

    void setMode(Mode m, const char* reason);
    void releaseDrag();
    int keyAt(const cv::Point2f& p) const;

    const Config& cfg_;
    VirtualInput& input_;
    Mode mode_ = Mode::Mouse;
    bool dragging_ = false;
    bool modeSwitchedThisHold_ = false;
    cv::Point2f cursor_{-1.f, -1.f};   // 평활화된 정규 좌표
    std::vector<Key> keys_;
    int selectedKey_ = -1;
    std::string typed_;
    std::string lastAction_;
    std::chrono::steady_clock::time_point lastActivity_;
};

const char* gestureName(Mode mode, int gesture);
