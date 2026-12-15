#import <Foundation/Foundation.h>
#import <Vision/Vision.h>
#import <CoreVideo/CoreVideo.h>
#include <cstring>
#include <string>

extern "C" {

/**
 * 使用 iOS 原生 Vision.framework (VNDetectBarcodesRequest) 从单通道 8-bit 亮度图 (Y plane) 极速识别 QR 二维码。
 * 零第三方依赖，支持倾斜、小尺寸与弱光二维码。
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
    if (!lumaBytes || width <= 16 || height <= 16 || !outTextBuf || outBufSize <= 1) {
        return false;
    }

    @autoreleasepool {
        CVPixelBufferRef pixelBuffer = NULL;
        CVReturn cvStatus = CVPixelBufferCreateWithBytes(
            kCFAllocatorDefault,
            (size_t)width,
            (size_t)height,
            kCVPixelFormatType_OneComponent8,
            (void*)lumaBytes,
            (size_t)width,
            NULL,
            NULL,
            NULL,
            &pixelBuffer);

        if (cvStatus != kCVReturnSuccess || pixelBuffer == NULL) {
            return false;
        }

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
}

} // extern "C"
