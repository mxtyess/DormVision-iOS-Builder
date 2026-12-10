#import <Foundation/Foundation.h>
#import <onnxruntime_objc/onnxruntime_objc.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace {

constexpr int kInputSize = 640;
constexpr int kNumClasses = 80;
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
    ORTEnv* env = nil;
    ORTSession* session = nil;
    NSString* inputName = nil;
    NSString* outputName = nil;
    std::string backendName = "cpu";

    dispatch_queue_t queue = nullptr;
    std::atomic<bool> busy{false};
    std::atomic<bool> disposed{false};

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
    std::fill(outNchw, outNchw + 3 * plane, 0.0f);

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
    float minScore)
{
    bool channelsFirst = (d1 == 84);
    int numBoxes = channelsFirst ? d2 : d1;
    int numCols = channelsFirst ? d1 : d2;
    if (numCols < 4 + kNumClasses || numBoxes <= 0) return {};

    std::vector<DetectionBox> candidates;
    candidates.reserve(64);

    for (int i = 0; i < numBoxes; ++i) {
        int bestCls = -1;
        float bestScore = minScore;

        if (channelsFirst) {
            for (int c = 0; c < kNumClasses; ++c) {
                float s = data[(4 + c) * numBoxes + i];
                if (s > bestScore) {
                    bestScore = s;
                    bestCls = c;
                }
            }
        } else {
            const float* row = data + i * numCols;
            for (int c = 0; c < kNumClasses; ++c) {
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

    @autoreleasepool {
        auto* ctx = new IosOnnxBridgeContext();
        NSError* error = nil;
        ctx->env = [[ORTEnv alloc] initWithLoggingLevel:ORTLoggingLevelWarning error:&error];
        if (error || !ctx->env) {
            NSLog(@"[DormVisionIosOnnx] ORTEnv init failed: %@", error);
            delete ctx;
            return nullptr;
        }

        ORTSessionOptions* opts = [[ORTSessionOptions alloc] init];
        [opts setGraphOptimizationLevel:ORTGraphOptimizationLevelAll error:&error];
        [opts setIntraOpNumThreads:std::max(1, threads) error:&error];

        std::string accel = acceleratorUtf8 ? acceleratorUtf8 : "auto";
        bool tryCoreML = (accel != "cpu");
        if (tryCoreML && ORTIsCoreMLExecutionProviderAvailable()) {
            ORTCoreMLExecutionProviderOptions* cmOpts = [[ORTCoreMLExecutionProviderOptions alloc] init];
            NSError* cmErr = nil;
            if ([opts appendCoreMLExecutionProviderWithOptions:cmOpts error:&cmErr]) {
                ctx->backendName = "coreml";
            } else {
                NSLog(@"[DormVisionIosOnnx] CoreML EP fallback to CPU: %@", cmErr);
                ctx->backendName = "cpu";
            }
        }

        NSString* nsPath = [NSString stringWithUTF8String:modelPathUtf8];
        ctx->session = [[ORTSession alloc] initWithEnv:ctx->env modelPath:nsPath sessionOptions:opts error:&error];
        if (error || !ctx->session) {
            NSLog(@"[DormVisionIosOnnx] ORTSession init failed: %@", error);
            delete ctx;
            return nullptr;
        }

        NSArray<NSString*>* inNames = [ctx->session inputNamesWithError:&error];
        NSArray<NSString*>* outNames = [ctx->session outputNamesWithError:&error];
        if (error || inNames.count == 0 || outNames.count == 0) {
            NSLog(@"[DormVisionIosOnnx] Failed to query model IO names: %@", error);
            delete ctx;
            return nullptr;
        }

        ctx->inputName = inNames[0];
        ctx->outputName = outNames[0];
        ctx->queue = dispatch_queue_create("com.dormvision.ios.ort", DISPATCH_QUEUE_SERIAL);
        return ctx;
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
    auto frameCopy = std::make_shared<std::vector<uint8_t>>(rgbaBytes, rgbaBytes + byteLen);

    dispatch_async(ctx->queue, ^{
        @autoreleasepool {
            if (ctx->disposed.load() || !ctx->session) {
                ctx->busy.store(false);
                return;
            }

            CFAbsoluteTime t0 = CFAbsoluteTimeGetCurrent();
            NSMutableData* inputData = [NSMutableData dataWithLength:3 * kInputSize * kInputSize * sizeof(float)];
            float* inputPtr = static_cast<float*>(inputData.mutableBytes);

            float scale = 1.0f, padX = 0.0f, padY = 0.0f;
            int uprightW = width, uprightH = height;
            PreprocessRgbaLetterbox(
                frameCopy->data(),
                width,
                height,
                rotationDeg,
                inputPtr,
                scale,
                padX,
                padY,
                uprightW,
                uprightH);

            CFAbsoluteTime t1 = CFAbsoluteTimeGetCurrent();
            NSError* error = nil;
            ORTValue* inputVal = [[ORTValue alloc] initWithTensorData:inputData
                                                          elementType:ORTTensorElementDataTypeFloat
                                                                shape:@[@1, @3, @(kInputSize), @(kInputSize)]
                                                                error:&error];

            NSDictionary<NSString*, ORTValue*>* outputs = nil;
            if (!error && inputVal) {
                outputs = [ctx->session runWithInputs:@{ctx->inputName: inputVal}
                                         outputNames:[NSSet setWithObject:ctx->outputName]
                                          runOptions:nil
                                               error:&error];
            }

            CFAbsoluteTime t2 = CFAbsoluteTimeGetCurrent();
            std::vector<DetectionBox> dets;
            if (!error && outputs && outputs[ctx->outputName]) {
                ORTValue* outVal = outputs[ctx->outputName];
                ORTTensorTypeAndShapeInfo* info = [outVal tensorTypeAndShapeInfoWithError:&error];
                NSData* outData = [outVal tensorDataWithError:&error];
                if (!error && info && outData && info.shape.count == 3) {
                    int d1 = info.shape[1].intValue;
                    int d2 = info.shape[2].intValue;
                    dets = DecodeYolo(
                        static_cast<const float*>(outData.bytes),
                        d1,
                        d2,
                        scale,
                        padX,
                        padY,
                        uprightW,
                        uprightH,
                        minScore);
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
            ctx->busy.store(false);
        }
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
    ctx->session = nil;
    ctx->env = nil;
    delete ctx;
}

} // extern "C"
