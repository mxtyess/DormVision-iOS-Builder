#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>

static UIViewController* DormVision_FindTopViewController(void) {
    UIWindow* keyWindow = nil;

    if (@available(iOS 13.0, *)) {
        NSSet<UIScene*>* connectedScenes = UIApplication.sharedApplication.connectedScenes;
        for (UIScene* scene in connectedScenes) {
            if (scene.activationState != UISceneActivationStateForegroundActive) {
                continue;
            }
            if (![scene isKindOfClass:[UIWindowScene class]]) {
                continue;
            }
            UIWindowScene* windowScene = (UIWindowScene*)scene;
            for (UIWindow* window in windowScene.windows) {
                if (window.isKeyWindow) {
                    keyWindow = window;
                    break;
                }
            }
            if (keyWindow != nil) {
                break;
            }
            if (windowScene.windows.count > 0) {
                keyWindow = windowScene.windows.firstObject;
            }
        }
    }

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    if (keyWindow == nil) {
        keyWindow = UIApplication.sharedApplication.keyWindow;
    }
    if (keyWindow == nil && UIApplication.sharedApplication.windows.count > 0) {
        keyWindow = UIApplication.sharedApplication.windows.firstObject;
    }
#pragma clang diagnostic pop

    UIViewController* topController = keyWindow.rootViewController;
    while (topController.presentedViewController != nil &&
           !topController.presentedViewController.isBeingDismissed) {
        topController = topController.presentedViewController;
    }
    return topController;
}

extern "C" {

void DormVision_ShareFile(const char* filePathUtf8) {
    if (filePathUtf8 == nullptr || filePathUtf8[0] == '\0') {
        NSLog(@"[DormVisionIosShare] Empty file path, aborting share.");
        return;
    }

    NSString* filePath = [NSString stringWithUTF8String:filePathUtf8];
    if (filePath == nil || filePath.length == 0) {
        NSLog(@"[DormVisionIosShare] Invalid UTF-8 file path.");
        return;
    }

    if (![[NSFileManager defaultManager] fileExistsAtPath:filePath]) {
        NSLog(@"[DormVisionIosShare] File does not exist at path: %@", filePath);
        return;
    }

    NSURL* fileUrl = [NSURL fileURLWithPath:filePath];
    if (fileUrl == nil) {
        NSLog(@"[DormVisionIosShare] Failed to build NSURL for path: %@", filePath);
        return;
    }

    dispatch_async(dispatch_get_main_queue(), ^{
        UIViewController* topVC = DormVision_FindTopViewController();
        if (topVC == nil || topVC.view == nil) {
            NSLog(@"[DormVisionIosShare] Could not resolve active UIViewController.");
            return;
        }

        UIActivityViewController* activityVC =
            [[UIActivityViewController alloc] initWithActivityItems:@[fileUrl]
                                              applicationActivities:nil];

        // 正确配置 popoverPresentationController，避免在 iPad 与新版 iOS 弹出崩溃
        UIPopoverPresentationController* popover = activityVC.popoverPresentationController;
        if (popover != nil) {
            popover.sourceView = topVC.view;
            CGRect bounds = topVC.view.bounds;
            popover.sourceRect = CGRectMake(
                CGRectGetMidX(bounds),
                CGRectGetMidY(bounds),
                1.0f,
                1.0f);
            popover.permittedArrowDirections = (UIPopoverArrowDirection)0;
        }

        [topVC presentViewController:activityVC animated:YES completion:nil];
    });
}

} // extern "C"
