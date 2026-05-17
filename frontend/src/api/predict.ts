import api from './index'
import type { ApiResponse, Prediction, PredictionResult, PriceTrendData, ModelComparison, PredictRequest, MultiPredictRequest } from '@/types'

export const predict = (data: PredictRequest): Promise<ApiResponse<PredictionResult>> =>
  api.post('/predict', data)

export const multiPredict = (data: MultiPredictRequest): Promise<ApiResponse<PredictionResult[]>> =>
  api.post('/predict/multi', data)

export const getModelInfo = (productId: number, modelType: string): Promise<ApiResponse<Record<string, unknown>>> =>
  api.get(`/models/${productId}/info`, { params: { model_type: modelType } })

export const getPredictions = (): Promise<ApiResponse<Prediction[]>> =>
  api.get('/predictions')

export const getComparison = (productId: number): Promise<ApiResponse<Record<string, ModelComparison[]>>> =>
  api.get('/analysis/comparison', { params: { product_id: productId } })

export const getTrend = (productId: number): Promise<ApiResponse<PriceTrendData[]>> =>
  api.get('/analysis/trend', { params: { product_id: productId } })

export const pretrainTransformer = (): Promise<ApiResponse<{ path: string }>> =>
  api.post('/models/pretrain/transformer')

export const finetuneTransformer = (productId: number): Promise<ApiResponse<PredictionResult>> =>
  api.post(`/models/finetune/${productId}`)

export const getGlobalAnalysis = (): Promise<ApiResponse<{
  exists: boolean
  num_products?: number
  overall_metrics?: { mae?: number; rmse?: number; mape?: number; r2?: number }
  best_10?: Array<{ product_id: number; product_name: string; mae: number; rmse: number; samples: number }>
  worst_10?: Array<{ product_id: number; product_name: string; mae: number; rmse: number; samples: number }>
  ranking?: Array<{ product_id: number; product_name: string; mae: number; rmse: number; samples: number }>
}>> =>
  api.get('/analysis/transformer/global')