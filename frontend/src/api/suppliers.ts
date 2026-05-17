import api from './index'
import type { ApiResponse, Supplier } from '@/types'

export const getSuppliers = (): Promise<ApiResponse<Supplier[]>> =>
  api.get('/suppliers')

export const createSupplier = (data: Partial<Supplier>): Promise<ApiResponse<Supplier>> =>
  api.post('/suppliers', data)

export const updateSupplier = (id: number, data: Partial<Supplier>): Promise<ApiResponse<Supplier>> =>
  api.put(`/suppliers/${id}`, data)