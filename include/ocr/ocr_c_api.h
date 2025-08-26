#pragma once
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct OCRHandle_t* OCRHandle;
typedef struct { float points[8]; float score; } OCRBoxC;
typedef struct { const char* text; float score; OCRBoxC box; } OCRWordC;
typedef struct { const OCRWordC* words; size_t count; } OCRResultC;

OCRHandle ocr_create(const char* det_model, const char* rec_model, const char* keys_path);
void ocr_destroy(OCRHandle h);
OCRResultC ocr_run_image(OCRHandle h, const char* image_path);

#ifdef __cplusplus
}
#endif