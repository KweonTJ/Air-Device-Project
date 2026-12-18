# Air Device Project

CNN 기반 손 제스처 인식으로 카메라 앞의 손가락 개수(0~5개)를 분류하고, X11 가상 입력을 통해 마우스와 키보드를 제어하는 C++/Python 기반 프로젝트입니다.

## 1. Project Overview

- **목적:** 별도 장비 없이 웹캠과 손동작만으로 마우스·키보드 조작
- **개발 언어:** C++, Python
- **주요 기술:** PyTorch, LibTorch(TorchScript), OpenCV, X11/XTest
- **인식 모델:** 6-class CNN (손가락 0~5개, 입력 96×96 RGB)
- **실행 환경:** Linux(X11) 기반 실시간 GUI 프로그램
- **개발 기간:** 2024년 9월 - 12월 (4개월)

## 2. Key Features

- **Gesture Recognition**
  - YCrCb 피부색 마스크와 윤곽선 검출로 인식 영역(ROI) 안의 손 위치 추출
  - 손 영역 크롭 이미지를 CNN에 입력해 손가락 개수(0~5) 분류
  - 신뢰도 임계값과 연속 프레임 안정화로 오인식 및 반복 입력 방지
- **Model Training**
  - 배경 합성, 피부톤 변화, 회전·확대·좌우반전, 조명·노이즈 증강으로 사용자 손과 환경에 대한 일반화
  - 학습 데이터에서 검증 데이터를 분리하고 최고 검증 정확도 모델 저장
  - TorchScript 변환 후 C++(LibTorch)에서 추론
- **Virtual Mouse**
  - 손끝 좌표를 화면 좌표로 매핑하고 지수 평활화로 커서 이동
  - 왼쪽·오른쪽 클릭 및 드래그
- **Virtual Keyboard**
  - 카메라 화면 위 QWERTY 키보드 오버레이
  - 손끝으로 키를 선택하고 제스처로 실제 키 입력(XTest)
  - 손가락 5개를 유지하면 마우스·키보드 모드 전환, 일정 시간 미사용 시 마우스 모드 복귀

| 손가락 | 마우스 모드 | 키보드 모드 |
|:---:|---|---|
| 0 | 일시정지 | 마우스 모드로 전환 |
| 1 | 커서 이동 | 키 선택 |
| 2 | 왼쪽 클릭 | 선택한 키 입력 |
| 3 | 드래그 | Backspace |
| 4 | 오른쪽 클릭 | Space |
| 5 (유지) | 키보드 모드로 전환 | 마우스 모드로 전환 |

## 3. Model Performance

| 항목 | 결과 |
|---|---|
| 데이터 | 학습 812장 / 검증 143장 / 테스트 306장 (클래스 0~5) |
| 검증 정확도 (최고) | 99.30% (60 epoch 중 53 epoch) |
| 테스트 정확도 (원본) | 100.00% (306/306), C++ LibTorch 추론에서도 동일 |
| 테스트 정확도 (배경·피부톤 변형) | 98.69% |

- 학습 이미지는 흰 배경에서 촬영되어 있어, 실제 환경의 배경과 다양한 손에 대응하도록 배경 합성 및 피부톤 변화 증강 적용
- 증강 적용 후 학습·검증 정확도가 함께 상승하여 기존 모델의 과적합(학습 100%, 검증 86%) 해소
- 학습 그래프: [`training_validation_graph.png`](Air%20Device%20Project/Model/training_validation_graph.png), 혼동 행렬: [`confusion_matrix.png`](Air%20Device%20Project/Model/confusion_matrix.png)

## 4. Source Code

- [`Air Device Project/Source/train.py`](Air%20Device%20Project/Source/train.py): 데이터 로드·증강, CNN 정의, 학습·검증·테스트 및 TorchScript 모델 저장
- [`Air Device Project/Source/AirDevice.h`](Air%20Device%20Project/Source/AirDevice.h): 설정, 제스처 인식, 가상 입력, 모드 관리 클래스 선언
- [`Air Device Project/Source/GestureRecognizer.cpp`](Air%20Device%20Project/Source/GestureRecognizer.cpp): 설정 파일 로드, 손 영역 검출, CNN 추론, 제스처 안정화
- [`Air Device Project/Source/VirtualDevice.cpp`](Air%20Device%20Project/Source/VirtualDevice.cpp): X11/XTest 마우스·키보드 입력, 제스처별 동작 및 키보드 오버레이
- [`Air Device Project/Source/main.cpp`](Air%20Device%20Project/Source/main.cpp): 카메라 입력과 실시간 처리 루프
- [`Air Device Project/Tests/test_model.cpp`](Air%20Device%20Project/Tests/test_model.cpp): C++(LibTorch) 모델 로드 및 테스트 데이터 정확도 검증
- [`Air Device Project/config.json`](Air%20Device%20Project/config.json): 카메라, 모델, 인식 영역, 제어 파라미터 설정
- [`Archive/`](Archive/): 손가락 개수별(0~5) 학습·테스트 이미지 데이터셋

## 5. Development Notes

- PyTorch(LibTorch), OpenCV, X11 및 XTest(`libxtst-dev`) 라이브러리 필요
- 빌드 및 실행

  ```bash
  cd "Air Device Project"
  python3 Source/train.py                      # 모델 학습 (Model/gesture_cnn.pt 생성)
  cmake -S . -B build && cmake --build build -j8
  ./build/Test_Model                           # C++ 모델 정확도 검증
  ./build/AirDevice                            # 실행 (--dry-run: 입력 이벤트 없이 인식만)
  ```

- 화면의 초록색 인식 영역 안에 손을 넣어 사용하며, 조명이나 피부색에 따라 `config.json`의 피부색 범위 조정 필요
- X11 환경 기준으로 작성되어 Wayland 세션에서는 마우스·키보드 제어가 동작하지 않을 수 있음
- 개발 당시의 소스코드로, 최신 라이브러리 환경에서는 일부 코드 수정이 필요할 수 있음
