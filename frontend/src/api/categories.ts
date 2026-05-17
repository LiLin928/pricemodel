import api from './index'
import type { ApiResponse, Category } from '@/types'

export const getCategories = (): Promise<ApiResponse<Category[]>> =>
  api.get('/categories')

export const getCategoryTree = (): Promise<ApiResponse<Category[]>> =>
  api.get('/categories/tree')

export const createCategory = (data: Partial<Category>): Promise<ApiResponse<Category>> =>
  api.post('/categories', data)