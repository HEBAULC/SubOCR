
 //
 //  hello.mm
 //  subocr
 //
 //  Created by 宁浩鉴 on 2024/11/3.
 //
extern "C"{
#include "interface.h"
}
 #include <Foundation/Foundation.h>
 #include <CoreVideo/CoreVideo.h>
 #include <iostream>
 #include <map>
 #include <vector>
// #include "opencv/opencv_impl.h"
 #include <opencv2/highgui.hpp>
 #include <chrono>

  #include "det_v3_960.h"
  #include "lang_cls.h"

  #include "rec_v3_zh.h"
  #include "rec_v3_en.h"
  #include "rec_v3_ja.h"
  #include "rec_v3_ko.h"


const int INFER_DET_BATCH_SIZE = 8;
const int INFER_DET_WIDTH = 960;
const int INFER_DET_HEIGHT = 768;

const int INFER_LANG_CLS_WIDTH = 512;
const int INFER_LANG_CLS_HEIGHT = 48;

const int INFER_REC_WIDTH = 960;
const int INFER_REC_HEIGHT = 48;
const int INFER_REC_SCALE_FACTOR = 8;

 extern "C" void debug_log(const char *s){
     NSString *str = [NSString stringWithCString:s encoding:NSUTF8StringEncoding];
     NSLog(@"%@", str);
 }
 struct InferenceImage{
     CVPixelBufferRef pixelBuffer;
     InferenceImage(int width, int height){
         CVReturn status = CVPixelBufferCreate(
             kCFAllocatorDefault,
             width,
             height,
             kCVPixelFormatType_32BGRA,
             NULL,
             &pixelBuffer
         );
         if (status != kCVReturnSuccess) {
             std::cerr << "Failed to create CVPixelBuffer!" << std::endl;
             exit(1);
         }
         CVPixelBufferLockBaseAddress(pixelBuffer, 0);
     }
     ~InferenceImage(){
         CVPixelBufferUnlockBaseAddress(pixelBuffer, 0);
         CVPixelBufferRelease(pixelBuffer);
     }
     CVImage getCVImage(){
         CVImage image;
         auto addr = CVPixelBufferGetBaseAddress(pixelBuffer);
         auto width = CVPixelBufferGetWidth(pixelBuffer);
         auto height = CVPixelBufferGetHeight(pixelBuffer);
         image.data = addr;
         image.width = int(width);
         image.height = int(height);
         image.bytes_per_row = int(CVPixelBufferGetBytesPerRow(pixelBuffer));
         image.cv_type = CV_TYPE_8UC4();
         return image;
     }
 };

 extern "C" InferenceImage* infer_image_init(int width, int height) { return new InferenceImage(width, height); }
 extern "C" void infer_image_deinit(InferenceImage *ii) { delete ii; }
 extern "C" CVImage infer_image_get_cv_image(InferenceImage *ii) { return ii->getCVImage(); }

 struct InferenceModel{
     NSObject *model;
     const InferenceModelTag tag;
     InferenceModel(const char *baseDir, InferenceModelTag tag):tag(tag){
         auto *dir = [[NSString alloc] initWithCString:baseDir];
//         NSURL *url;
//         NSError *error = nullptr;
          switch(tag){
              case MODEL_DET:
//                  url = [[NSURL alloc] initFileURLWithPath:[NSString stringWithFormat:@"%@/%@", dir, @"det_v3.mlmodelc"]];
//                  model = [[det_v3 alloc] initWithContentsOfURL:url error:&error];
                  model = [[det_v3_960 alloc] init];
                  break;
              case MODEL_LANG_CLS:
//                  url = [[NSURL alloc] initFileURLWithPath:[NSString stringWithFormat:@"%@/%@", dir, @"lang_cls.mlmodelc"]];
//                  model = [[lang_cls alloc] initWithContentsOfURL:url error:&error];
                  model = [[lang_cls alloc] init];
                  break;
              case MODEL_REC_ZH:
//                  url = [[NSURL alloc] initFileURLWithPath:[NSString stringWithFormat:@"%@/%@", dir, @"rec_v3_zh.mlmodelc"]];
//                  model = [[rec_v3_zh alloc] initWithContentsOfURL:url error:&error];
                  model = [[rec_v3_zh alloc] init];
                  break;
              case MODEL_REC_EN:
//                  url = [[NSURL alloc] initFileURLWithPath:[NSString stringWithFormat:@"%@/%@", dir, @"rec_v3_en.mlmodelc"]];
//                  model = [[rec_v3_en alloc] initWithContentsOfURL:url error:&error];
                  model = [[rec_v3_en alloc] init];
                  break;
              case MODEL_REC_JA:
//                  url = [[NSURL alloc] initFileURLWithPath:[NSString stringWithFormat:@"%@/%@", dir, @"rec_v3_ja.mlmodelc"]];
//                  model = [[rec_v3_ja alloc] initWithContentsOfURL:url error:&error];
                  model = [[rec_v3_ja alloc] init];
                  break;
              case MODEL_REC_KO:
//                  url = [[NSURL alloc] initFileURLWithPath:[NSString stringWithFormat:@"%@/%@", dir, @"rec_v3_ko.mlmodelc"]];
//                  model = [[rec_v3_ko alloc] initWithContentsOfURL:url error:&error];
                  model = [[rec_v3_ko alloc] init];
                  break;
              default:
                  std::cout << "unknown model tag: " << tag << std::endl;
          }
//          if(error){
//              auto desc = error.description;
//              std::cerr << [desc UTF8String] << std::endl;
//              exit(1);
//          }
     }
     void inference(InferenceImage **images, CVImage **outputs, int batch_size, int use_batch){
         if(batch_size <= 0){
             return;
         }
         @autoreleasepool {
             switch(tag){
                 case MODEL_DET:
                     inferenceDet(images, outputs, batch_size, use_batch);
                     break;
                 case MODEL_LANG_CLS:
                     inferenceLangCls(images, outputs, batch_size, use_batch);
                     break;
                 case MODEL_REC_ZH:
                 case MODEL_REC_EN:
                 case MODEL_REC_JA:
                 case MODEL_REC_KO:
                     inferenceRec(images, outputs, batch_size, use_batch);
                     break;
                 default:
                     std::cout << "unknown model tag: " << tag << std::endl;
                     break;
             }
         }
     }
 private:
     void inferenceDet(InferenceImage **images, CVImage **outputs, int batch_size, int use_batch){
          det_v3_960 *m = (det_v3_960 *)model;
          NSArray<det_v3_960Output *> *res = [[NSMutableArray<det_v3_960Output *> alloc] init];
          if(use_batch != 0){
              NSMutableArray *input = [[NSMutableArray alloc] init];
              for(int i=0;i<batch_size;i++){
                  auto image = images[i];
                  auto pixelBuffer = image->pixelBuffer;
                  det_v3_960Input *data = [[det_v3_960Input alloc] initWithImage:pixelBuffer];
                  [input addObject:data];
              }
              auto options = [[MLPredictionOptions alloc] init];
  //            auto inputCount = [input count];
  //            for(int i=0;i<1000000;i++){
  //                auto start = std::chrono::high_resolution_clock::now();
                  res = [m predictionsFromInputs:input options:options error:NULL];
  //                auto end = std::chrono::high_resolution_clock::now();
  //                auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
  //                std::cout << "elapsedMs: " << elapsedMs << std::endl;
  //            }
            
          }else{
              auto *tmp = [[NSMutableArray<det_v3_960Output *> alloc] init];
              for(int i=0;i<batch_size;i++){
                  auto image = images[i];
                  auto pixelBuffer = image->pixelBuffer;
  //                for(int i=0;i<1000000;i++){
  //                    auto start = std::chrono::high_resolution_clock::now();
                  auto preds = [m predictionFromImage:pixelBuffer error:NULL];
                  [tmp addObject:preds];
  //                    auto end = std::chrono::high_resolution_clock::now();
  //                    auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
  //                    std::cout << "elapsedMs: " << elapsedMs << std::endl;
  //                }
              }
              res = tmp;
          }
  //        auto resCount = [res count];
        
          for(int i=0;i<[res count];i++) {
              det_v3_960Output *preds = [res objectAtIndex:i];
              MLMultiArray *mlPreds = [preds preds];
              void *data = [mlPreds dataPointer];

              auto shape = [mlPreds shape];
            
              auto strides = [mlPreds strides];
              auto paddedWidth = [[strides objectAtIndex:2] intValue];
              auto width = [[shape objectAtIndex:3] intValue];
              auto height = [[shape objectAtIndex:2] intValue];
              CVImage *outImage = outputs[i];
              auto outDst = outImage->data;
            
              auto dstImage = cv_image(outDst, width, height, CV_TYPE_32FC1(), outImage->bytes_per_row);
            
              auto type = [mlPreds dataType];
              if(type == MLMultiArrayDataTypeFloat16){
                  auto srcImage = cv_image(data, width, height, CV_TYPE_16FC1(), paddedWidth*2);
                  cv_fp16_to_fp32(srcImage, dstImage);
//                  auto mat = cvMatFromCVImage(dstImage);
              }else if(type == MLMultiArrayDataTypeFloat32){
                  auto srcImage = cv_image(data, width, height, CV_TYPE_32FC1(), paddedWidth*4);
                  cv_copy(srcImage, dstImage);
              }else{
                  std::cout << "Unsupported ml type: \(preds.dataType)" << std::endl;
                  return;
              }
          }
     }
     void inferenceLangCls(InferenceImage **images, CVImage **outputs, int batch_size, int use_batch){
          lang_cls * m = (lang_cls *)model;
          if(batch_size != 1 || use_batch != 0){
              std::cout << "lang cls does not support batch inference!" << std::endl;
              return;
          }
          InferenceImage *image = images[0];
          CVImage *output = outputs[0];
        
          auto preds = [m predictionFromImage:image->pixelBuffer error:nullptr];

          auto var = [preds var_255];
  //        auto res = [[var objectAtIndexedSubscript:0] intValue];
          int *x = (int *)(output->data);
          *x = [[var objectAtIndexedSubscript:0] intValue];
     }
     void inferenceRec(InferenceImage **images, CVImage **outputs, int batch_size, int use_batch){
          if(batch_size != 1 || use_batch != 0){
              std::cout << "rec does not support batch inference!" << std::endl;
              return;
          }
          InferenceImage *image = images[0];
          CVImage *output = outputs[0];
          auto ret = [output](MLMultiArray *preds)->void{
              void *data = [preds dataPointer];
              memcpy(output->data, data, output->width * output->height * sizeof(int));
          };
          switch(tag){
              case MODEL_REC_ZH:{
                  rec_v3_zh *m = (rec_v3_zh *)model;
                  auto preds = [m predictionFromImage:image->pixelBuffer error:nullptr];
                  ret([preds preds]);
                  break;
              }
              case MODEL_REC_EN:{
                  rec_v3_en *m = (rec_v3_en *)model;
                  auto preds = [m predictionFromImage:image->pixelBuffer error:nullptr];
                  ret([preds preds]);
                  break;
              }
              case MODEL_REC_JA:{
                  rec_v3_ja *m = (rec_v3_ja *)model;
                  auto preds = [m predictionFromImage:image->pixelBuffer error:nullptr];
                  ret([preds preds]);
                  break;
              }
              case MODEL_REC_KO:{
                  rec_v3_ko *m = (rec_v3_ko *)model;
                  auto preds = [m predictionFromImage:image->pixelBuffer error:nullptr];
                  ret([preds preds]);
                  break;
              }
              default:
                  std::cout << "unknown model tag: " << tag << std::endl;
                  return;
          }
     }
    
 };


 extern "C" InferenceModel *infer_model_init(const char *baseDir, InferenceModelTag tag){ return new InferenceModel(baseDir, tag); }
 extern "C" void infer_model_deinit(InferenceModel *m){ delete m; }
 extern "C" void infer_model_inference(InferenceModel *m, InferenceImage **images, CVImage **outputs, int batch_size, int use_batch){
     m->inference(images, outputs, batch_size, use_batch);
 }

 //extern "C" void infer_read_lang_keys_file(SubtitleLanguage lang, char* out){
 //    auto name = @"";
 //    switch (lang) {
 //        case LANG_ZH:
 //            name = @"keys_zh";
 //            break;
 //        case LANG_EN:
 //            name = @"keys_en";
 //            break;
 //        case LANG_JA:
 //            name = @"keys_ja";
 //            break;
 //        case LANG_KO:
 //            name = @"keys_ko";
 //            break;
 //        default:
 //            std::cout << "unkonwn language: " << lang << std::endl;
 //            name = @"keys_zh";
 //            break;
 //    }
 //    auto url = [[NSBundle mainBundle] URLForResource:name withExtension:@"txt"];
 //    auto contents = [[NSString alloc] initWithContentsOfURL:url encoding:NSUTF8StringEncoding error:nullptr];
 //    std::string str = [contents UTF8String];
 //    const char *src = str.c_str();
 //    if(strlen(src) >= INFER_LANG_KEYS_FILE_MAX_SIZE){
 //        std::cout << "infer_read_lang_keys_file: file is too large with size " << strlen(src) << std::endl;
 //    }
 //    strncpy(out, src, INFER_LANG_KEYS_FILE_MAX_SIZE);
 //}

extern "C" CString infer_load_lang_keys(const char *baseDir, SubtitleLanguage lang){
    auto name = @"";
    switch (lang) {
        case LANG_ZH:
            name = @"keys_zh";
            break;
        case LANG_EN:
            name = @"keys_en";
            break;
        case LANG_JA:
            name = @"keys_ja";
            break;
        case LANG_KO:
            name = @"keys_ko";
            break;
        default:
            std::cout << "unkonwn language: " << lang << std::endl;
            name = @"keys_zh";
            break;
    }
    auto url = [[NSBundle mainBundle] URLForResource:name withExtension:@"txt"];
    auto contents = [[NSString alloc] initWithContentsOfURL:url encoding:NSUTF8StringEncoding error:nullptr];
    std::string str = [contents UTF8String];
    auto res = charArrayMalloc(str.size() + 1);
    strncpy(res.data, str.c_str(), str.size()+1);
    return res;
}
