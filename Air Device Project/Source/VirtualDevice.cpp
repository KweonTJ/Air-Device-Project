// X11 가상 마우스/키보드 + 모드 관리
#include "AirDevice.h"

#include <X11/Xlib.h>
#include <X11/extensions/XTest.h>

#include <iostream>

// ------------------------------------------------------------------
// 제스처 매핑
// ------------------------------------------------------------------
const char* gestureName(Mode mode, int g) {
    static const char* mouse[] = {"Pause", "Move", "Left Click", "Drag", "Right Click", "Keyboard (hold)"};
    static const char* kbd[] = {"Mouse Mode", "Select Key", "Type Key", "Backspace", "Space", "Mouse (hold)"};
    if (g < 0 || g > 5) return "-";
    return mode == Mode::Mouse ? mouse[g] : kbd[g];
}

// ------------------------------------------------------------------
// VirtualInput (X11 / XTest)
// ------------------------------------------------------------------
VirtualInput::VirtualInput(bool dryRun) : dryRun_(dryRun) {
    if (dryRun_) return;
    display_ = XOpenDisplay(nullptr);
    if (!display_) {
        std::cerr << "[Input] X 디스플레이를 열 수 없습니다 (DISPLAY 확인).\n";
        return;
    }
    int ev, err, major, minor;
    if (!XTestQueryExtension(display_, &ev, &err, &major, &minor)) {
        std::cerr << "[Input] XTest 확장을 사용할 수 없습니다.\n";
        XCloseDisplay(display_);
        display_ = nullptr;
    }
}

VirtualInput::~VirtualInput() {
    if (display_) XCloseDisplay(display_);
}

cv::Size VirtualInput::screenSize() const {
    if (!display_) return {1920, 1080};
    int s = DefaultScreen(display_);
    return {DisplayWidth(display_, s), DisplayHeight(display_, s)};
}

void VirtualInput::moveTo(int x, int y) {
    if (!display_) return;
    XTestFakeMotionEvent(display_, -1, x, y, CurrentTime);
    XFlush(display_);
}

void VirtualInput::press(int button, bool down) {
    if (dryRun_) std::cout << "[Input] button " << button << (down ? " down\n" : " up\n");
    if (!display_) return;
    XTestFakeButtonEvent(display_, button, down ? True : False, CurrentTime);
    XFlush(display_);
}

void VirtualInput::click(int button) {
    press(button, true);
    press(button, false);
}

void VirtualInput::tapKey(const std::string& keysym) {
    if (dryRun_) std::cout << "[Input] key " << keysym << "\n";
    if (!display_) return;
    KeySym sym = XStringToKeysym(keysym.c_str());
    KeyCode code = sym == NoSymbol ? 0 : XKeysymToKeycode(display_, sym);
    if (!code) {
        std::cerr << "[Input] 알 수 없는 키: " << keysym << "\n";
        return;
    }
    XTestFakeKeyEvent(display_, code, True, CurrentTime);
    XTestFakeKeyEvent(display_, code, False, CurrentTime);
    XFlush(display_);
}

// ------------------------------------------------------------------
// DeviceController
// ------------------------------------------------------------------
DeviceController::DeviceController(const Config& cfg, VirtualInput& input)
    : cfg_(cfg), input_(input), lastActivity_(std::chrono::steady_clock::now()) {
    // 키보드 배열 (활성 영역 기준 정규 좌표)
    const std::vector<std::string> rows = {"1234567890", "QWERTYUIOP", "ASDFGHJKL", "ZXCVBNM"};
    const float rowH = 1.f / 5.f;
    for (size_t r = 0; r < rows.size(); ++r) {
        const float keyW = 1.f / 10.f;
        const float offset = (1.f - keyW * rows[r].size()) / 2.f;
        for (size_t c = 0; c < rows[r].size(); ++c) {
            std::string ch(1, rows[r][c]);
            std::string sym(1, static_cast<char>(std::tolower(rows[r][c])));
            keys_.push_back({ch, sym, {offset + keyW * c, rowH * r, keyW, rowH}});
        }
    }
    keys_.push_back({"Space", "space", {0.0f, rowH * 4, 0.5f, rowH}});
    keys_.push_back({"Bksp", "BackSpace", {0.5f, rowH * 4, 0.25f, rowH}});
    keys_.push_back({"Enter", "Return", {0.75f, rowH * 4, 0.25f, rowH}});
}

void DeviceController::setMode(Mode m, const char* reason) {
    if (m == mode_) return;
    releaseDrag();
    mode_ = m;
    selectedKey_ = -1;
    lastActivity_ = std::chrono::steady_clock::now();
    lastAction_ = std::string(m == Mode::Mouse ? "Mouse mode" : "Keyboard mode") + " (" + reason + ")";
    std::cout << "[Mode] " << lastAction_ << "\n";
}

void DeviceController::releaseDrag() {
    if (dragging_) {
        input_.press(1, false);
        dragging_ = false;
    }
}

int DeviceController::keyAt(const cv::Point2f& p) const {
    for (size_t i = 0; i < keys_.size(); ++i)
        if (keys_[i].rect.contains(p)) return static_cast<int>(i);
    return -1;
}

void DeviceController::update(const Detection& det, const GestureFilter& filter, bool changed) {
    const int g = filter.stable();
    const auto now = std::chrono::steady_clock::now();
    const bool hasTip = det.handFound && det.tipNorm.x >= 0.f;

    // 손끝 좌표 평활화
    if (hasTip) {
        if (cursor_.x < 0.f) cursor_ = det.tipNorm;
        cursor_ += (det.tipNorm - cursor_) * cfg_.smoothing;
    }

    // 손가락 5개 길게 유지 -> 모드 전환
    if (g != 5) modeSwitchedThisHold_ = false;
    if (g == 5 && !modeSwitchedThisHold_ && filter.heldFrames() >= cfg_.modeSwitchFrames) {
        modeSwitchedThisHold_ = true;
        setMode(mode_ == Mode::Mouse ? Mode::Keyboard : Mode::Mouse, "5 fingers");
        return;
    }

    if (g >= 0 && g != 5) lastActivity_ = now;

    if (mode_ == Mode::Mouse) {
        if (g != 3) releaseDrag();
        switch (g) {
            case 1:  // 커서 이동
            case 3:  // 드래그 (누른 채 이동)
                if (g == 3 && changed) {
                    input_.press(1, true);
                    dragging_ = true;
                    lastAction_ = "Drag start";
                }
                if (hasTip) {
                    cv::Size scr = input_.screenSize();
                    input_.moveTo(cvRound(cursor_.x * (scr.width - 1)), cvRound(cursor_.y * (scr.height - 1)));
                }
                break;
            case 2:
                if (changed) { input_.click(1); lastAction_ = "Left click"; }
                break;
            case 4:
                if (changed) { input_.click(3); lastAction_ = "Right click"; }
                break;
            default:
                break;  // 0: 일시정지, -1: 인식 없음
        }
        return;
    }

    // ---- 키보드 모드 ----
    switch (g) {
        case 0:
            if (changed) setMode(Mode::Mouse, "fist");
            return;
        case 1:
            if (hasTip) selectedKey_ = keyAt(cursor_);
            break;
        case 2:
            if (changed && selectedKey_ >= 0) {
                const Key& k = keys_[selectedKey_];
                input_.tapKey(k.keysym);
                if (k.keysym == "BackSpace") { if (!typed_.empty()) typed_.pop_back(); }
                else if (k.keysym == "space") typed_ += ' ';
                else if (k.keysym == "Return") typed_.clear();
                else typed_ += k.label;
                lastAction_ = "Type: " + k.label;
            }
            break;
        case 3:
            if (changed) {
                input_.tapKey("BackSpace");
                if (!typed_.empty()) typed_.pop_back();
                lastAction_ = "Backspace";
            }
            break;
        case 4:
            if (changed) { input_.tapKey("space"); typed_ += ' '; lastAction_ = "Space"; }
            break;
        default:
            break;
    }
    if (typed_.size() > 30) typed_.erase(0, typed_.size() - 30);

    if (now - lastActivity_ > std::chrono::seconds(cfg_.keyboardIdleTimeoutSec))
        setMode(Mode::Mouse, "idle timeout");
}

void DeviceController::draw(cv::Mat& frame, const cv::Rect& area) const {
    if (mode_ == Mode::Keyboard) {
        cv::Mat overlay = frame.clone();
        for (size_t i = 0; i < keys_.size(); ++i) {
            const auto& k = keys_[i];
            cv::Rect r(area.x + cvRound(k.rect.x * area.width), area.y + cvRound(k.rect.y * area.height),
                       cvRound(k.rect.width * area.width), cvRound(k.rect.height * area.height));
            const bool sel = static_cast<int>(i) == selectedKey_;
            cv::rectangle(overlay, r, sel ? cv::Scalar(0, 200, 255) : cv::Scalar(60, 60, 60), cv::FILLED);
            cv::rectangle(overlay, r, cv::Scalar(220, 220, 220), 1);
            int base = 0;
            const double scale = k.label.size() > 1 ? 0.4 : 0.55;
            cv::Size ts = cv::getTextSize(k.label, cv::FONT_HERSHEY_SIMPLEX, scale, 1, &base);
            cv::putText(overlay, k.label, {r.x + (r.width - ts.width) / 2, r.y + (r.height + ts.height) / 2},
                        cv::FONT_HERSHEY_SIMPLEX, scale, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
        }
        cv::addWeighted(overlay, 0.6, frame, 0.4, 0, frame);
        cv::putText(frame, "Text: " + typed_, {10, frame.rows - 15}, cv::FONT_HERSHEY_SIMPLEX, 0.6,
                    cv::Scalar(0, 255, 0), 2, cv::LINE_AA);
    }
    if (cursor_.x >= 0.f) {
        cv::Point p(area.x + cvRound(cursor_.x * area.width), area.y + cvRound(cursor_.y * area.height));
        cv::circle(frame, p, 7, dragging_ ? cv::Scalar(0, 0, 255) : cv::Scalar(255, 255, 0), 2);
    }
    cv::putText(frame, mode_ == Mode::Mouse ? "MOUSE MODE" : "KEYBOARD MODE", {10, 25},
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 255), 2, cv::LINE_AA);
    if (!lastAction_.empty())
        cv::putText(frame, lastAction_, {10, 75}, cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(255, 255, 255), 1,
                    cv::LINE_AA);
}
