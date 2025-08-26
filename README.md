# RK3588 高性能 OCR C++ 工程（Mac 开发 / RKNN 部署）

- Mac 开发（默认 ONNXRuntime 后端）：
```bash
brew install cmake pkg-config opencv onnxruntime
mkdir build && cd build
cmake ..
cmake --build . -j
./ocr_cli ../samples/demo.jpg models/det.onnx models/rec.onnx models/keys.txt
```

- RK3588 交叉编译（需 rknn-toolkit2 & librknn_api）：
```bash
cmake -B build-rk -DCMAKE_TOOLCHAIN_FILE=cmake/toolchain-aarch64-linux-gnu.cmake -DDEPLOY_RKNN=ON -DRKNN_ROOT=/opt/rknn ..
cmake --build build-rk -j
```

> 注意：本仓库未包含实际模型文件。请将 PP-OCR 系列 ONNX 放入 `models/`，或转换为 RKNN 放入 `models/rknn/`。