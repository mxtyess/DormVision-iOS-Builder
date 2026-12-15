#import <Foundation/Foundation.h>
#include <onnxruntime/onnxruntime_cxx_api.h>
#include <onnxruntime/coreml_provider_factory.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace {

constexpr int kInputSize = 640;
constexpr float kIouThreshold = 0.45f;
constexpr int kMaxDetections = 12;

struct DetectionBox {
    int clsId;
    float score;
    float x1;
    float y1;
    float x2;
    float y2;
};

struct IosOnnxBridgeContext {
    std::unique_ptr<Ort::Env> env;
    std::unique_ptr<Ort::Session> session;
    std::string inputName;
    std::string outputName;
    std::string backendName = "cpu";
    std::atomic<int> detectedNumClasses{0};

    dispatch_queue_t queue = nullptr;
    std::atomic<bool> busy{false};
    std::atomic<bool> disposed{false};

    // 预分配复用推理缓冲，消除每帧 5~8MB 堆 malloc/free 引起的 iOS Jetsam OOM 闪退
    std::vector<float> inputScratch;
    std::vector<uint8_t> rgbaScratch;

    std::mutex resultMutex;
    std::vector<float> pendingPacked;
    bool hasPending = false;
};

static float ComputeIoU(const DetectionBox& a, const DetectionBox& b) {
    float ix1 = std::max(a.x1, b.x1);
    float iy1 = std::max(a.y1, b.y1);
    float ix2 = std::min(a.x2, b.x2);
    float iy2 = std::min(a.y2, b.y2);
    float iw = std::max(0.0f, ix2 - ix1);
    float ih = std::max(0.0f, iy2 - iy1);
    float inter = iw * ih;
    if (inter <= 0.0f) return 0.0f;
    float areaA = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
    float areaB = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
    float uni = areaA + areaB - inter;
    return uni > 0.0f ? (inter / uni) : 0.0f;
}

static void PreprocessRgbaLetterbox(
    const uint8_t* rgba,
    int srcW,
    int srcH,
    int rotDeg,
    float* outNchw,
    float& outScale,
    float& outPadX,
    float& outPadY,
    int& outUprightW,
    int& outUprightH)
{
    int rot = ((rotDeg % 360) + 360) % 360;
    bool swapXY = (rot == 90 || rot == 270);
    outUprightW = swapXY ? srcH : srcW;
    outUprightH = swapXY ? srcW : srcH;

    outScale = std::min(
        static_cast<float>(kInputSize) / std::max(1, outUprightW),
        static_cast<float>(kInputSize) / std::max(1, outUprightH));
    float resizedW = outUprightW * outScale;
    float resizedH = outUprightH * outScale;
    outPadX = (kInputSize - resizedW) * 0.5f;
    outPadY = (kInputSize - resizedH) * 0.5f;

    const int plane = kInputSize * kInputSize;
    constexpr float kPadValue = 114.0f / 255.0f;
    std::fill(outNchw, outNchw + 3 * plane, kPadValue);

    float invScale = 1.0f / std::max(1e-5f, outScale);
    int dstXStart = std::max(0, static_cast<int>(std::floor(outPadX)));
    int dstXEnd = std::min(kInputSize, static_cast<int>(std::ceil(outPadX + resizedW)));
    int dstYStart = std::max(0, static_cast<int>(std::floor(outPadY)));
    int dstYEnd = std::min(kInputSize, static_cast<int>(std::ceil(outPadY + resizedH)));

    for (int dy = dstYStart; dy < dstYEnd; ++dy) {
        int uy = std::min(outUprightH - 1, std::max(0, static_cast<int>((dy - outPadY) * invScale)));
        for (int dx = dstXStart; dx < dstXEnd; ++dx) {
            int ux = std::min(outUprightW - 1, std::max(0, static_cast<int>((dx - outPadX) * invScale)));

            int sx = ux;
            int sy = uy;
            if (rot == 90) {
                sx = uy;
                sy = srcH - 1 - ux;
            } else if (rot == 180) {
                sx = srcW - 1 - ux;
                sy = srcH - 1 - uy;
            } else if (rot == 270) {
                sx = srcW - 1 - uy;
                sy = ux;
            }

            sx = std::min(srcW - 1, std::max(0, sx));
            sy = std::min(srcH - 1, std::max(0, sy));
            int sIdx = (sy * srcW + sx) * 4;
            int dIdx = dy * kInputSize + dx;

            outNchw[dIdx] = rgba[sIdx] / 255.0f;
            outNchw[plane + dIdx] = rgba[sIdx + 1] / 255.0f;
            outNchw[plane * 2 + dIdx] = rgba[sIdx + 2] / 255.0f;
        }
    }
}

static std::vector<DetectionBox> DecodeYolo(
    const float* data,
    int d1,
    int d2,
    float scale,
    float padX,
    float padY,
    int uprightW,
    int uprightH,
    float minScore,
    int* outNumClasses = nullptr)
{
    if (!data || d1 <= 0 || d2 <= 0) return {};

    // 1) End-to-End NMS-Free 格式：[1, N, 6|7] = [x1, y1, x2, y2, score, clsId]
    if (d2 >= 6 && d2 <= 7 && d1 <= 2000) {
        float maxCoord = 0.0f;
        for (int i = 0; i < d1; ++i) {
            const float* row = data + i * d2;
            for (int j = 0; j < 4; ++j) {
                float a = std::fabs(row[j]);
                if (a > maxCoord) maxCoord = a;
            }
        }
        float k = (maxCoord <= 1.5f) ? static_cast<float>(kInputSize) : 1.0f;

        std::vector<DetectionBox> e2e;
        e2e.reserve(32);
        for (int i = 0; i < d1; ++i) {
            const float* row = data + i * d2;
            float score = row[4];
            int clsId = static_cast<int>(std::lround(row[5]));
            if (score < minScore || clsId < 0) continue;

            float x1 = std::max(0.0f, std::min(1.0f, ((row[0] * k - padX) / scale) / uprightW));
            float y1 = std::max(0.0f, std::min(1.0f, ((row[1] * k - padY) / scale) / uprightH));
            float x2 = std::max(0.0f, std::min(1.0f, ((row[2] * k - padX) / scale) / uprightW));
            float y2 = std::max(0.0f, std::min(1.0f, ((row[3] * k - padY) / scale) / uprightH));
            if (x2 - x1 <= 0.01f || y2 - y1 <= 0.01f) continue;

            e2e.push_back({clsId, score, x1, y1, x2, y2});
        }
        std::sort(e2e.begin(), e2e.end(), [](const DetectionBox& a, const DetectionBox& b) {
            return a.score > b.score;
        });
        if (static_cast<int>(e2e.size()) > kMaxDetections) {
            e2e.resize(kMaxDetections);
        }
        return e2e;
    }

    // 2) Raw-Head 格式：同时支持 [1, 4+nc, 8400] 与 [1, 8400, 4+nc]（动态适配 80 类 COCO 与 14 类宿舍模型）
    bool channelsFirst = (d1 < d2);
    int numCols = channelsFirst ? d1 : d2;
    int numBoxes = channelsFirst ? d2 : d1;
    int numClasses = std::min(d1, d2) - 4;
    if (numClasses < 1 || numBoxes <= 0 || numCols < 5) return {};
    if (outNumClasses) {
        *outNumClasses = numClasses;
    }

    std::vector<DetectionBox> candidates;
    candidates.reserve(64);

    for (int i = 0; i < numBoxes; ++i) {
        int bestCls = -1;
        float bestScore = minScore;

        if (channelsFirst) {
            for (int c = 0; c < numClasses; ++c) {
                float s = data[(4 + c) * numBoxes + i];
                if (s > bestScore) {
                    bestScore = s;
                    bestCls = c;
                }
            }
        } else {
            const float* row = data + i * numCols;
            for (int c = 0; c < numClasses; ++c) {
                float s = row[4 + c];
                if (s > bestScore) {
                    bestScore = s;
                    bestCls = c;
                }
            }
        }

        if (bestCls < 0) continue;

        float cx = channelsFirst ? data[0 * numBoxes + i] : data[i * numCols + 0];
        float cy = channelsFirst ? data[1 * numBoxes + i] : data[i * numCols + 1];
        float w = channelsFirst ? data[2 * numBoxes + i] : data[i * numCols + 2];
        float h = channelsFirst ? data[3 * numBoxes + i] : data[i * numCols + 3];
        if (w <= 1.0f || h <= 1.0f) continue;

        float x1 = std::max(0.0f, std::min(1.0f, ((cx - w * 0.5f - padX) / scale) / uprightW));
        float y1 = std::max(0.0f, std::min(1.0f, ((cy - h * 0.5f - padY) / scale) / uprightH));
        float x2 = std::max(0.0f, std::min(1.0f, ((cx + w * 0.5f - padX) / scale) / uprightW));
        float y2 = std::max(0.0f, std::min(1.0f, ((cy + h * 0.5f - padY) / scale) / uprightH));
        if (x2 - x1 <= 0.01f || y2 - y1 <= 0.01f) continue;

        candidates.push_back({bestCls, bestScore, x1, y1, x2, y2});
    }

    std::sort(candidates.begin(), candidates.end(), [](const DetectionBox& a, const DetectionBox& b) {
        return a.score > b.score;
    });

    std::vector<DetectionBox> selected;
    for (const auto& cand : candidates) {
        bool suppressed = false;
        for (const auto& kept : selected) {
            if (kept.clsId == cand.clsId && ComputeIoU(kept, cand) > kIouThreshold) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) {
            selected.push_back(cand);
            if (static_cast<int>(selected.size()) >= kMaxDetections) break;
        }
    }

    return selected;
}

} // namespace

extern "C" {

void* DV_OnnxCreate(const char* modelPathUtf8, const char* acceleratorUtf8, int threads) {
    if (!modelPathUtf8) return nullptr;

    try {
        auto* ctx = new IosOnnxBridgeContext();
        ctx->inputScratch.resize(3 * kInputSize * kInputSize, 114.0f / 255.0f);
        ctx->env.reset(new Ort::Env(ORT_LOGGING_LEVEL_WARNING, "DormVisionIos"));

        Ort::SessionOptions opts;
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        opts.SetIntraOpNumThreads(std::max(1, std::min(threads, 2)));

        std::string accel = acceleratorUtf8 ? acceleratorUtf8 : "auto";
        if (accel != "cpu") {
            uint32_t coremlFlags = COREML_FLAG_ONLY_ENABLE_DEVICE_WITH_ANE;
            OrtStatus* status = OrtSessionOptionsAppendExecutionProvider_CoreML(opts, coremlFlags);
            if (status == nullptr) {
                ctx->backendName = "coreml";
            } else {
                const char* msg = Ort::GetApi().GetErrorMessage(status);
                NSLog(@"[DormVisionIosOnnx] CoreML EP fallback to CPU: %s", msg ? msg : "unknown");
                Ort::GetApi().ReleaseStatus(status);
                ctx->backendName = "cpu";
            }
        }

        try {
            ctx->session.reset(new Ort::Session(*ctx->env, modelPathUtf8, opts));
        } catch (const Ort::Exception& coremlErr) {
            NSLog(@"[DormVisionIosOnnx] CoreML session failed (%s), retrying CPU...", coremlErr.what());
            Ort::SessionOptions cpuOpts;
            cpuOpts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            cpuOpts.SetIntraOpNumThreads(std::max(1, std::min(threads, 2)));
            ctx->backendName = "cpu";
            ctx->session.reset(new Ort::Session(*ctx->env, modelPathUtf8, cpuOpts));
        }

        Ort::AllocatorWithDefaultOptions allocator;
        auto inName = ctx->session->GetInputNameAllocated(0, allocator);
        auto outName = ctx->session->GetOutputNameAllocated(0, allocator);
        ctx->inputName = inName.get() ? inName.get() : "images";
        ctx->outputName = outName.get() ? outName.get() : "output0";

        // 尝试从模型静态输出张量形状预探测类别数（动态维度模型将在首帧推理时更新）
        try {
            auto outTypeInfo = ctx->session->GetOutputTypeInfo(0);
            auto tensorInfo = outTypeInfo.GetTensorTypeAndShapeInfo();
            auto outShape = tensorInfo.GetShape();
            if (outShape.size() == 3 && outShape[1] > 0 && outShape[2] > 0) {
                bool isEndToEnd = (outShape[2] >= 6 && outShape[2] <= 7 && outShape[1] <= 2000);
                if (!isEndToEnd) {
                    int nc = static_cast<int>(std::min(outShape[1], outShape[2])) - 4;
                    if (nc >= 1) {
                        ctx->detectedNumClasses.store(nc);
                    }
                }
            }
        } catch (...) {
            // 忽略动态维度查询异常
        }

        ctx->queue = dispatch_queue_create("com.dormvision.ios.ort", DISPATCH_QUEUE_SERIAL);
        return ctx;
    } catch (const Ort::Exception& e) {
        NSLog(@"[DormVisionIosOnnx] Init failed: %s", e.what());
        return nullptr;
    }
}

bool DV_OnnxIsBusy(void* handle) {
    if (!handle) return false;
    auto* ctx = static_cast<IosOnnxBridgeContext*>(handle);
    return ctx->busy.load();
}

const char* DV_OnnxGetBackend(void* handle) {
    if (!handle) return "uninitialized";
    auto* ctx = static_cast<IosOnnxBridgeContext*>(handle);
    return ctx->backendName.c_str();
}

int DV_OnnxGetNumClasses(void* handle) {
    if (!handle) return 0;
    auto* ctx = static_cast<IosOnnxBridgeContext*>(handle);
    return ctx->detectedNumClasses.load();
}

bool DV_OnnxSubmitRgba(
    void* handle,
    const uint8_t* rgbaBytes,
    int width,
    int height,
    int rotationDeg,
    int frameId,
    float minScore)
{
    if (!handle || !rgbaBytes || width <= 0 || height <= 0) return false;
    auto* ctx = static_cast<IosOnnxBridgeContext*>(handle);
    if (ctx->disposed.load()) return false;

    bool expected = false;
    if (!ctx->busy.compare_exchange_strong(expected, true)) {
        return false;
    }

    size_t byteLen = static_cast<size_t>(width) * static_cast<size_t>(height) * 4;
    if (ctx->rgbaScratch.size() != byteLen) {
        ctx->rgbaScratch.resize(byteLen);
    }
    std::memcpy(ctx->rgbaScratch.data(), rgbaBytes, byteLen);

    dispatch_async(ctx->queue, ^{
        if (ctx->disposed.load() || !ctx->session) {
            ctx->busy.store(false);
            return;
        }

        try {
            CFAbsoluteTime t0 = CFAbsoluteTimeGetCurrent();
            float scale = 1.0f, padX = 0.0f, padY = 0.0f;
            int uprightW = width, uprightH = height;
            PreprocessRgbaLetterbox(
                ctx->rgbaScratch.data(),
                width,
                height,
                rotationDeg,
                ctx->inputScratch.data(),
                scale,
                padX,
                padY,
                uprightW,
                uprightH);

            CFAbsoluteTime t1 = CFAbsoluteTimeGetCurrent();
            std::array<int64_t, 4> inputShape = {1, 3, kInputSize, kInputSize};
            Ort::MemoryInfo memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
                memInfo,
                ctx->inputScratch.data(),
                ctx->inputScratch.size(),
                inputShape.data(),
                inputShape.size());

            const char* inputNames[] = {ctx->inputName.c_str()};
            const char* outputNames[] = {ctx->outputName.c_str()};
            auto outputs = ctx->session->Run(
                Ort::RunOptions{nullptr},
                inputNames,
                &inputTensor,
                1,
                outputNames,
                1);

            CFAbsoluteTime t2 = CFAbsoluteTimeGetCurrent();
            std::vector<DetectionBox> dets;
            if (!outputs.empty() && outputs[0].IsTensor()) {
                auto info = outputs[0].GetTensorTypeAndShapeInfo();
                auto shape = info.GetShape();
                if (shape.size() == 3) {
                    const float* outPtr = outputs[0].GetTensorData<float>();
                    int runtimeNumClasses = 0;
                    dets = DecodeYolo(
                        outPtr,
                        static_cast<int>(shape[1]),
                        static_cast<int>(shape[2]),
                        scale,
                        padX,
                        padY,
                        uprightW,
                        uprightH,
                        minScore,
                        &runtimeNumClasses);
                    if (runtimeNumClasses >= 1) {
                        ctx->detectedNumClasses.store(runtimeNumClasses);
                    }
                }
            }

            CFAbsoluteTime t3 = CFAbsoluteTimeGetCurrent();
            float preMs = static_cast<float>((t1 - t0) * 1000.0);
            float inferMs = static_cast<float>((t2 - t1) * 1000.0);
            float postMs = static_cast<float>((t3 - t2) * 1000.0);

            std::vector<float> packed;
            packed.reserve(5 + dets.size() * 6);
            packed.push_back(static_cast<float>(frameId));
            packed.push_back(preMs);
            packed.push_back(inferMs);
            packed.push_back(postMs);
            packed.push_back(static_cast<float>(dets.size()));
            for (const auto& d : dets) {
                packed.push_back(static_cast<float>(d.clsId));
                packed.push_back(d.score);
                packed.push_back(d.x1);
                packed.push_back(d.y1);
                packed.push_back(d.x2);
                packed.push_back(d.y2);
            }

            {
                std::lock_guard<std::mutex> lock(ctx->resultMutex);
                ctx->pendingPacked = std::move(packed);
                ctx->hasPending = true;
            }
        } catch (const Ort::Exception& e) {
            NSLog(@"[DormVisionIosOnnx] Inference failed: %s", e.what());
        }
        ctx->busy.store(false);
    });

    return true;
}

int DV_OnnxPoll(void* handle, float* outBuffer, int maxFloats) {
    if (!handle || !outBuffer || maxFloats <= 0) return 0;
    auto* ctx = static_cast<IosOnnxBridgeContext*>(handle);
    std::lock_guard<std::mutex> lock(ctx->resultMutex);
    if (!ctx->hasPending) return 0;

    int count = std::min(maxFloats, static_cast<int>(ctx->pendingPacked.size()));
    std::memcpy(outBuffer, ctx->pendingPacked.data(), static_cast<size_t>(count) * sizeof(float));
    ctx->hasPending = false;
    return count;
}

void DV_OnnxRelease(void* handle) {
    if (!handle) return;
    auto* ctx = static_cast<IosOnnxBridgeContext*>(handle);
    ctx->disposed.store(true);
    if (ctx->queue) {
        dispatch_sync(ctx->queue, ^{});
    }
    ctx->session.reset();
    ctx->env.reset();
    delete ctx;
}

} // extern "C"
