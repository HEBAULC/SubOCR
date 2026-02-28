

#ifndef SUBOCR_H
#define SUBOCR_H

#ifdef __cplusplus
extern "C"{
#endif

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT 
#endif

#define DECLARE_INT(name) EXPORT const int name();
#define DEFINE_INT(name, value) extern "C" const int name(){return value;};

#include <stdint.h>
#include <stddef.h>

#define DEFINE_ARRAY_TYPE(T) \
typedef struct { \
    size_t size; \
    T *data; \
} T##Array; \
EXPORT T##Array T##ArrayMalloc( size_t size); \
EXPORT void T##Array##Free(T##Array array);    \


//DEFINE_ARRAY_TYPE(UChar)
DEFINE_ARRAY_TYPE(uint8_t)



typedef struct BoundingBox{
    int center_x, center_y, width, height;
}BoundingBox;
DEFINE_ARRAY_TYPE(BoundingBox)
EXPORT int bbox_left(const BoundingBox *bbox);
EXPORT int bbox_right(const BoundingBox *bbox);
EXPORT int bbox_top(const BoundingBox *bbox);
EXPORT int bbox_bottom(const BoundingBox *bbox);

typedef enum SubtitleLanguage{
    LANG_ZH=0,
    LANG_EN,
    LANG_JA,
    LANG_KO
}SubtitleLanguage;
typedef struct SubtitleAnchor{
    int center_x, center_y, height;
    SubtitleLanguage lang;
    int is_primary;
    /* 用于语言识别 */
    int avg_width, min_width, mid_width, max_width;
}SubtitleAnchor;
DEFINE_ARRAY_TYPE(SubtitleAnchor)


DECLARE_INT(CV_TYPE_64FC1)
DECLARE_INT(CV_TYPE_32FC1)
DECLARE_INT(CV_TYPE_16FC1)
DECLARE_INT(CV_TYPE_8UC1)
DECLARE_INT(CV_TYPE_8UC3)
DECLARE_INT(CV_TYPE_8UC4)

// extern const int CV_TYPE_64FC1;
// extern const int CV_TYPE_32FC1;
// extern const int CV_TYPE_16FC1;
// extern const int CV_TYPE_8UC1;
// extern const int CV_TYPE_8UC3;
// extern const int CV_TYPE_8UC4;



/* OpenCV相关桥接定义 */
typedef struct CVImage{
    void *data;
    int width;
    int height;
    int cv_type;
    int bytes_per_row;
}CVImage;
typedef struct CVColor{
    int r, g, b;
}CVColor;
DEFINE_ARRAY_TYPE(CVColor)

EXPORT CVImage cv_image(void *data, int width, int height, int cv_type, int bytes_per_row);

EXPORT void cv_copy(CVImage src, CVImage dst);
EXPORT void cv_argb_to_bgr(CVImage src, CVImage dst);
EXPORT void cv_bgr_to_argb(CVImage src, CVImage dst);

extern const int CV_CVT_BGR2GRAY;
extern const int CV_CVT_GRAY2BGR;
EXPORT void cv_convert_color(CVImage src, CVImage dst, int cvtCode);

/* 等比缩放 */
EXPORT void cv_resize(CVImage srcImage, CVImage dstImage);
//extern RGB cv_get_anchor_color(int idx);
//extern int cv_get_max_num_anchors();
EXPORT void cv_copy(CVImage src, CVImage dst);
EXPORT void cv_fp16_to_fp32(CVImage fp16Src, CVImage fp32Dst);

EXPORT void debug_imshow(const char *name, CVImage imageARGB);
EXPORT void debug_log(const char *msg);


/* 算法核心接口 */
typedef struct SubocrContext SubocrContext;
EXPORT int subocr_is_preinited(const char *pathResources);
EXPORT void subocr_preinit(const char *pathResources);
EXPORT SubocrContext *subocr_init(const char *pathResources);
EXPORT void subocr_deinit(SubocrContext *ctx);
EXPORT BoundingBoxArray subocr_detect(SubocrContext *ctx, CVImage input);
EXPORT SubtitleAnchorArray subocr_lang_cls(SubocrContext *ctx, CVImage image, BoundingBoxArray bboxes);
EXPORT void subocr_plot_bboxes(CVImage image, BoundingBoxArray bboxes, SubtitleAnchorArray anchors, CVColorArray colors);

// CString
DEFINE_ARRAY_TYPE(char)
typedef charArray CString;
// CString Array
DEFINE_ARRAY_TYPE(CString)
// Subtitle
typedef struct Subtitle{
    int64_t start_us;
    int64_t end_us;
    CStringArray cstringArray;
}Subtitle;
DEFINE_ARRAY_TYPE(Subtitle)
EXPORT SubtitleArray subocr_query_new_subtitles(SubocrContext *ctx);

    
EXPORT int subocr_start_predet(SubocrContext *ctx, const char *videoPath, int64_t maxSec, SubtitleLanguage defaultLang);
EXPORT int subocr_start_pipeline(SubocrContext *ctx, const char *videoPath, int fps, SubtitleAnchorArray anchors, int64_t minSubtitleUs);
EXPORT void subocr_stop_all(SubocrContext *ctx);

EXPORT SubtitleAnchorArray subocr_query_anchors(SubocrContext *ctx);


typedef struct SubocrProgress{
   int is_finished;
   int64_t start_us;
   int64_t current_us;
   int64_t duration_us;
   double speed_up;
}SubocrProgress;
EXPORT SubocrProgress subocr_query_progress(SubocrContext *ctx);

EXPORT charArray subocr_encode_png(CVImage image);


/* 推理上下文，需要平台特定实现 */
typedef struct InferenceImage InferenceImage;
InferenceImage* infer_image_init(int width, int height);
void infer_image_deinit(InferenceImage *img);
CVImage infer_image_get_cv_image(InferenceImage *ii);

typedef enum InferenceModelTag{
    MODEL_DET = 0,
    MODEL_LANG_CLS,
    MODEL_REC_ZH,
    MODEL_REC_EN,
    MODEL_REC_JA,
    MODEL_REC_KO
}InferenceModelTag;
typedef struct InferenceModel InferenceModel;
InferenceModel *infer_model_init(const char *baseDir, InferenceModelTag tag);
void infer_model_deinit(InferenceModel *m);
void infer_model_inference(InferenceModel *m, InferenceImage **images, CVImage **outputs, int batch_size, int use_batch);

extern const char *INFER_TRT_POSTFIX;
extern const char *INFER_ONNX_POSTFIX;

extern const char *INFER_DET_MODEL_NAME;
extern const int INFER_DET_BATCH_SIZE;
extern const int INFER_DET_WIDTH;
extern const int INFER_DET_HEIGHT;
const int infer_get_det_batch_size();
const int infer_get_det_width();
const int infer_get_det_height();

extern const char *INFER_LANG_CLS_MODEL_NAME;
extern const int INFER_LANG_CLS_WIDTH;
extern const int INFER_LANG_CLS_HEIGHT;
const int infer_get_lang_cls_width();
const int infer_get_lang_cls_height();

const char *infer_get_rec_model_name(SubtitleLanguage lang);
const char *infer_get_rec_key_name(SubtitleLanguage lang);
extern const char * INFER_REC_KEY_POSTFIX;
extern const int INFER_REC_WIDTH;
extern const int INFER_REC_HEIGHT;
extern const int INFER_REC_SCALE_FACTOR;
const int infer_get_rec_width();
const int infer_get_rec_height();
const int infer_get_rec_scale_factor();

int infer_cal_edit_distance(const char *a, const char *b);

//#define INFER_LANG_KEYS_FILE_MAX_SIZE (16*1024*1024)
//void infer_read_lang_keys_file(SubtitleLanguage lang, char *out);
CString infer_load_lang_keys(const char *baseDir, SubtitleLanguage lang);


typedef struct VideoFrame VideoFrame;
// constructor and deconstructor
EXPORT VideoFrame *vf_init(const int width, const int height);
// EXPORT VideoFrame *vf_from_data(void *data, const int width, const int height, const int bytes_per_row);
EXPORT void vf_deinit(VideoFrame *f);
// data
EXPORT void *vf_get_data(VideoFrame *f);
EXPORT const int vf_get_width(VideoFrame *f);
EXPORT const int vf_get_height(VideoFrame *f);
EXPORT const int vf_get_bytes_per_row(VideoFrame *f);
EXPORT const int64_t vf_get_timestamp_us(VideoFrame *f);
EXPORT const int vf_get_eof(VideoFrame *f);    // return 0 if not eof, 1 if eof.
EXPORT const char * vf_get_error(VideoFrame *f);
EXPORT const int vf_get_num_channels(VideoFrame *f);


typedef struct VideoDecoder VideoDecoder;
// constructor and deconstructor
EXPORT VideoDecoder *vd_init(const char *path);
EXPORT void vd_deinit(VideoDecoder *dec);
// meta data
EXPORT const char *vd_get_path(VideoDecoder *dec);
EXPORT const int vd_get_width(VideoDecoder *dec);
EXPORT const int vd_get_height(VideoDecoder *dec);
EXPORT const int64_t vd_get_start_us(VideoDecoder *dec);
EXPORT const int64_t vd_get_duration_us(VideoDecoder *dec);
EXPORT const char *vd_get_error(VideoDecoder *dec);
// operation
EXPORT void vd_open(VideoDecoder *d, int reorderSize, int targetWidth, int targetHeight);
EXPORT void vd_close(VideoDecoder *d);
EXPORT void vd_decode(VideoDecoder *d, VideoFrame *f, int64_t minTimestampUs, VideoFrame *sf);
// EXPORT void vd_scale(VideoDecoder *d, VideoFrame *src, VideoFrame *dst);
EXPORT void vd_seek(VideoDecoder *d, int64_t timestampUs);

#ifdef __cplusplus
}
#endif
#endif
