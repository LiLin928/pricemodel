/** frontend/src/api/training.ts - 模型训练 API */

import axios from 'axios'

const API = axios.create({ baseURL: 'http://127.0.0.1:8000' })

export interface TrainedModel {
  product_id: number
  product_name: string
  model_type: string
  model_version: string
  metrics: {
    mae?: number
    rmse?: number
    mape?: number
    r2?: number
    train_samples?: number
  }
  is_trained: boolean
}

export interface ProductModelStatus {
  model_type: string
  model_version: string
  metrics: Record<string, number>
  is_trained: boolean
}

export interface TrainingResult {
  model_type: string
  metrics: Record<string, number>
  train_samples: number
  feature_importance?: Record<string, number>
}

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

export interface BatchTrainResult {
  success: number
  failed: number
  errors: Array<{ product_id: number; name: string; reason: string }>
}

/** 获取训练状态统计 */
export async function getTrainingStatus(): Promise<{ data: TrainingStatus }> {
  const r = await API.get('/api/training/status')
  return r.data
}

/** 批量训练指定模型类型（所有商品） */
export async function batchTrain(modelType: string, limit = 50): Promise<{ data: BatchTrainResult }> {
  const r = await API.post(`/api/training/batch/${modelType}`, null, { params: { limit } })
  return r.data
}

/** 获取所有已训练模型列表 */
export async function getTrainedModels(): Promise<{ data: TrainedModel[] }> {
  const r = await API.get('/api/training/models')
  return r.data
}

/** 获取指定商品的模型状态 */
export async function getProductModels(productId: number): Promise<{ data: ProductModelStatus[] }> {
  const r = await API.get(`/api/training/models/${productId}`)
  return r.data
}

/** 训练 Prophet 模型 */
export async function trainProphet(productId: number): Promise<{ data: TrainingResult }> {
  const r = await API.post(`/api/training/prophet/${productId}`)
  return r.data
}

/** 训练 LightGBM 模型 */
export async function trainLGBM(productId: number): Promise<{ data: TrainingResult }> {
  const r = await API.post(`/api/training/lgbm/${productId}`)
  return r.data
}

/** 训练 Transformer 模型 */
export async function trainTransformer(productId: number, usePretrained = true): Promise<{ data: TrainingResult }> {
  const r = await API.post(`/api/training/transformer/${productId}`, null, {
    params: { use_pretrained: usePretrained }
  })
  return r.data
}

/** 预训练 Transformer（全局） */
export async function pretrainTransformer(): Promise<{ data: { path: string } }> {
  const r = await API.post('/api/training/transformer/pretrain')
  return r.data
}

/** 全量训练全局 Transformer 模型 */
export async function trainGlobalTransformer(): Promise<{ data: {
  model_type: string
  num_products: number
  total_samples: number
  metrics: {
    overall: { mae?: number; rmse?: number; mape?: number; r2?: number }
    per_product?: Record<string, { mae?: number; rmse?: number }>
  }
  training_time_seconds: number
} }> {
  const r = await API.post('/api/training/transformer/global')
  return r.data
}

/** 增量更新全局 Transformer 模型 */
export async function incrementalUpdateTransformer(
  freezeEmbedding: boolean = true,
  epochs: number = 10
): Promise<{ data: {
  affected_products: number[]
  new_products: number[]
  epochs: number
  samples: number
} }> {
  const r = await API.post('/api/training/transformer/incremental', null, {
    params: { freeze_embedding: freezeEmbedding, epochs }
  })
  return r.data
}

/** 获取全局 Transformer 模型状态 */
export async function getGlobalTransformerStatus(): Promise<{ data: {
  exists: boolean
  model_type?: string
  num_products?: number
  total_samples?: number
  metrics?: {
    overall?: { mae?: number; rmse?: number; mape?: number; r2?: number }
    per_product?: Record<string, { mae?: number; rmse?: number }>
  }
  last_training_time?: string
  model_version?: string
} }> {
  const r = await API.get('/api/training/transformer/global/status')
  return r.data
}

/** 全量训练全局 LightGBM 模型 */
export async function trainGlobalLGBM(): Promise<{ data: {
  model_type: string
  num_products: number
  total_samples: number
  metrics: {
    overall: { mae?: number; rmse?: number; mape?: number; r2?: number }
    per_product?: Record<string, { mae?: number; rmse?: number }>
  }
  training_time_seconds: number
} }> {
  const r = await API.post('/api/training/lgbm/global')
  return r.data
}

/** 增量更新全局 LightGBM 模型 */
export async function incrementalUpdateLGBM(
  epochs: number = 5
): Promise<{ data: {
  new_products: number[]
  total_samples: number
  epochs: number
} }> {
  const r = await API.post('/api/training/lgbm/incremental', null, {
    params: { epochs }
  })
  return r.data
}

/** 获取全局 LightGBM 模型状态 */
export async function getGlobalLGBMStatus(): Promise<{ data: {
  exists: boolean
  model_type?: string
  num_products?: number
  total_samples?: number
  metrics?: {
    overall?: { mae?: number; rmse?: number; mape?: number; r2?: number }
    per_product?: Record<string, { mae?: number; rmse?: number }>
  }
  last_training_time?: string
  model_version?: string
} }> {
  const r = await API.get('/api/training/lgbm/global/status')
  return r.data
}

/** 删除模型 */
export async function deleteModel(productId: number, modelType: string): Promise<{ message: string }> {
  const r = await API.delete(`/api/training/models/${productId}/${modelType}`)
  return r.data
}