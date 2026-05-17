import api from './index'
import type { ApiResponse, Product, ProductListResponse, PriceRecord, Prediction } from '@/types'

export const getProducts = (params?: Record<string, unknown>): Promise<ApiResponse<ProductListResponse>> =>
  api.get('/products', { params })

export const getProduct = (id: number): Promise<ApiResponse<Product>> =>
  api.get(`/products/${id}`)

export const createProduct = (data: Partial<Product>): Promise<ApiResponse<Product>> =>
  api.post('/products', data)

export const updateProduct = (id: number, data: Partial<Product>): Promise<ApiResponse<Product>> =>
  api.put(`/products/${id}`, data)

export const deleteProduct = (id: number): Promise<ApiResponse<null>> =>
  api.delete(`/products/${id}`)

export const getProductPrices = (id: number): Promise<ApiResponse<PriceRecord[]>> =>
  api.get(`/products/${id}/prices`)

export const getProductPredictions = (id: number): Promise<ApiResponse<Prediction[]>> =>
  api.get(`/products/${id}/predictions`)