// API 响应结构
export interface ApiResponse<T = unknown> {
  success: boolean
  message: string
  data: T
}

// 商品
export interface Product {
  id: number
  name: string
  sku?: string
  brand?: string
  category_id?: number
  category_name?: string
  spec?: string
  unit?: string
  min_order_qty?: number
  status?: string
  price_count?: number
  latest_price?: number
  created_at?: string
  updated_at?: string
}

// 商品列表响应
export interface ProductListResponse {
  items: Product[]
  total: number
}

// 分类
export interface Category {
  id: number
  name: string
  parent_id?: number
  level: number
  created_at?: string
  children?: Category[]
}

// 供应商
export interface Supplier {
  id: number
  name: string
  region?: string
  tier?: string
  contact?: string
  created_at?: string
}

// 价格记录
export interface PriceRecord {
  id: number
  product_id: number
  supplier_id?: number
  record_date: string
  purchase_price: number
  market_price?: number
  order_quantity?: number
  shipping_cost?: number
  payment_days?: number
  currency?: string
  notes?: string
  created_at?: string
  supplier_name?: string
  product_name?: string
}

// 价格趋势数据
export interface PriceTrendData {
  date: string
  purchase_price: number
  market_price?: number
  order_quantity?: number
}

// 预测结果
export interface Prediction {
  id: number
  product_id: number
  predict_date: string
  predicted_price: number
  model_type: string
  confidence_lower?: number
  confidence_upper?: number
  feature_importance?: string
  model_version?: string
  created_at?: string
  product_name?: string
}

// 预测请求
export interface PredictRequest {
  product_id: number
  model_type: string
  months?: number
}

// 多模型预测请求
export interface MultiPredictRequest {
  product_id: number
  model_types?: string[]
  months?: number
}

// 预测结果（API 返回）
export interface PredictionResult {
  predict_date: string
  predicted_price: number
  model_type: string
  confidence_lower?: number
  confidence_upper?: number
  feature_importance?: Record<string, number>
  model_version?: string
  error?: string
}

// CSV 导入结果
export interface CSVImportResult {
  total_rows: number
  success_rows: number
  failed_rows: number
  errors: Array<{ row: number; field: string; reason: string }>
  warnings: Array<{ row: number; field: string; reason: string }>
}

// 模型对比数据
export interface ModelComparison {
  predict_date: string
  predicted_price: number
  confidence_lower?: number
  confidence_upper?: number
}

// 已训练模型状态
export interface ProductModelStatus {
  model_type: string
  model_version: string
  metrics: Record<string, number>
  is_trained: boolean
}

// 训练状态统计
export interface TrainingStatus {
  total_products: number
  trained_counts: {
    prophet: number
    lgbm: number
    transformer: number
  }
  untrained_count: number
  untrained_products: Array<{ id: number; name: string; sku?: string }>
}

// 批量训练结果
export interface BatchTrainResult {
  success: number
  failed: number
  errors: Array<{ product_id: number; name: string; reason: string }>
}