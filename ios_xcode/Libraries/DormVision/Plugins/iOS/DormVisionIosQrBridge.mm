#import <Foundation/Foundation.h>
#import <Vision/Vision.h>
#import <CoreVideo/CoreVideo.h>
#include <cstring>
#include <string>

extern "C" {

/**
 * 使用 iOS 原生 Vision.framework (VNDetectBarcodesRequest) 从单通道 8-bit 亮度图 (Y plane) 识别 QR 二维码。
 * 使用独立拷贝 CVPixelBufferCreate + @try/@catch 防护，杜绝后台线程野指针或异常导致 iOS 闪退。
 */
bool DV_QrDetectFromLuma(
    const uint8_t* lumaBytes,
    int width,
    int height,
    char* outTextBuf,
    int outBufSize,
    float* outNormCenterX,
    float* outNormCenterY)
{
    if (!lumaBytes || width <= 16 || height <= 16 || width > 1024 || height > 1024 || !outTextBuf || outBufSize <= 1) {
        return false;
    }

    @autoreleasepool {
        CVPixelBufferRef pixelBuffer = NULL;
        @try {
            CVReturn cvStatus = CVPixelBufferCreate(
                kCFAllocatorDefault,
                (size_t)width,
                (size_t)height,
                kCVPixelFormatType_OneComponent8,
                NULL,
                &pixelBuffer);

            if (cvStatus != kCVReturnSuccess || pixelBuffer == NULL) {
                return false;
            }

            if (CVPixelBufferLockBaseAddress(pixelBuffer, 0) != kCVReturnSuccess) {
                CVPixelBufferRelease(pixelBuffer);
                return false;
            }

            uint8_t* dstBase = (uint8_t*)CVPixelBufferGetBaseAddress(pixelBuffer);
            size_t dstStride = CVPixelBufferGetBytesPerRow(pixelBuffer);
            if (dstBase != NULL && dstStride >= (size_t)width) {
                for (int y = 0; y < height; ++y) {
                    std::memcpy(dstBase + y * dstStride, lumaBytes + y * width, (size_t)width);
                }
            }
            CVPixelBufferUnlockBaseAddress(pixelBuffer, 0);

            __block std::string detectedText;
            __block float centerX = 0.5f;
            __block float centerY = 0.5f;
            __block bool found = false;

            VNDetectBarcodesRequest* request = [[VNDetectBarcodesRequest alloc]
                initWithCompletionHandler:^(VNRequest* req, NSError* error) {
                    if (error != nil || req.results == nil) return;
                    for (VNObservation* obs in req.results) {
                        if (![obs isKindOfClass:[VNBarcodeObservation class]]) continue;
                        VNBarcodeObservation* barcode = (VNBarcodeObservation*)obs;
                        NSString* payload = barcode.payloadStringValue;
                        if (payload != nil && payload.length > 0) {
                            const char* utf8 = [payload UTF8String];
                            if (utf8 != NULL) {
                                detectedText = utf8;
                                CGRect box = barcode.boundingBox;
                                centerX = (float)(box.origin.x + box.size.width * 0.5);
                                centerY = (float)(box.origin.y + box.size.height * 0.5);
                                found = true;
                                break;
                            }
                        }
                    }
                }];

            request.symbologies = @[ VNBarcodeSymbologyQR ];

            VNImageRequestHandler* handler = [[VNImageRequestHandler alloc]
                initWithCVPixelBuffer:pixelBuffer
                              options:@{}];

            NSError* performError = nil;
            [handler performRequests:@[ request ] error:&performError];
            CVPixelBufferRelease(pixelBuffer);
            pixelBuffer = NULL;

            if (!found || detectedText.empty()) {
                return false;
            }

            size_t copyLen = detectedText.size();
            if (copyLen >= (size_t)outBufSize) {
                copyLen = (size_t)outBufSize - 1;
            }
            std::memcpy(outTextBuf, detectedText.data(), copyLen);
            outTextBuf[copyLen] = '\0';

            if (outNormCenterX) *outNormCenterX = centerX;
            if (outNormCenterY) *outNormCenterY = centerY;
            return true;
        }
        @catch (NSException* ex) {
            NSLog(@"[DormVisionIosQr] Exception caught safely: %@", ex.reason);
            if (pixelBuffer != NULL) {
                CVPixelBufferRelease(pixelBuffer);
            }
            return false;
        }
    }
}

} // extern "C"
