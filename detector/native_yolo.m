// Synchronous bridge to the exact MLProgram compiled by the CoreML EP.
// The Python caller owns both buffers for the duration of each call.
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <string.h>

static BOOL compatible(MLFeatureDescription *feature, NSArray *shape) {
    MLMultiArrayConstraint *array = feature.multiArrayConstraint;
    return array && array.dataType == MLMultiArrayDataTypeFloat32 &&
           [array.shape isEqual:shape];
}

void *yolo_open(const char *path) {
    @autoreleasepool {
        @try {
            NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
            MLModelConfiguration *config = [MLModelConfiguration new];
            config.computeUnits = MLComputeUnitsAll;
            NSError *error = nil;
            MLModel *model = [MLModel modelWithContentsOfURL:url configuration:config error:&error];
            MLModelDescription *description = model.modelDescription;
            NSDictionary *inputs = description.inputDescriptionsByName;
            NSDictionary *outputs = description.outputDescriptionsByName;
            if (inputs.count != 1 || outputs.count != 1 ||
                !compatible(inputs[@"images"], @[@1, @3, @640, @640]) ||
                !compatible(outputs[@"output0"], @[@1, @84, @8400])) {
                return NULL;
            }
            return (__bridge_retained void *)model;
        } @catch (NSException *exception) {
            return NULL;
        }
    }
}

void yolo_close(void *handle) {
    @autoreleasepool {
        (void)CFBridgingRelease(handle);
    }
}

static MLMultiArray *wrap(float *data, NSArray *shape, NSArray *strides) {
    return [[MLMultiArray alloc] initWithDataPointer:data
                                             shape:shape
                                          dataType:MLMultiArrayDataTypeFloat32
                                           strides:strides
                                       deallocator:nil error:nil];
}

int yolo_predict(void *handle, float *pixels, float *result) {
    @autoreleasepool {
        @try {
            MLModel *model = (__bridge MLModel *)handle;
            MLMultiArray *input = wrap(pixels, @[@1, @3, @640, @640],
                                       @[@1228800, @409600, @640, @1]);
            NSArray *shape = @[@1, @84, @8400];
            NSArray *strides = @[@705600, @8400, @1];
            MLMultiArray *backing = wrap(result, shape, strides);
            if (!input || !backing) return 1;
            MLDictionaryFeatureProvider *provider = [[MLDictionaryFeatureProvider alloc]
                initWithDictionary:@{@"images": input} error:nil];
            if (!provider) return 2;
            MLPredictionOptions *options = [MLPredictionOptions new];
            options.outputBackings = @{@"output0": backing};
            id<MLFeatureProvider> output = [model predictionFromFeatures:provider
                                                               options:options error:nil];
            MLMultiArray *value = [output featureValueForName:@"output0"].multiArrayValue;
            if (value.dataType != MLMultiArrayDataTypeFloat32 ||
                ![value.shape isEqual:shape] || ![value.strides isEqual:strides]) return 3;
            // CoreML can decline the caller's backing. Never return unfilled data.
            if (value != backing) {
                __block BOOL copied = NO;
                [value getBytesWithHandler:^(const void *bytes, NSInteger length) {
                    if (length >= (NSInteger)(705600 * sizeof(float))) {
                        memmove(result, bytes, 705600 * sizeof(float));
                        copied = YES;
                    }
                }];
                if (!copied) return 4;
            }
            return 0;
        } @catch (NSException *exception) {
            return 5;
        }
    }
}
