export type OcrEngine =
  | 'manga_ocr'
  | 'paddle_ocr'
  | 'paddleocr_vl'
  | 'baidu_ocr'
  | 'ai_vision'
  | '48px_ocr'

export type HybridOcrEngine = Extract<OcrEngine, 'manga_ocr' | '48px_ocr'>

export type TextDetector = 'ctd' | 'yolo' | 'default'

export type TranslationProvider = string
export type HqTranslationProvider = string
export type PluginAgentProvider = HqTranslationProvider
