import api from './index'
import type { ApiResponse, PriceRecord, CSVImportResult } from '@/types'

export const addPriceRecord = (data: Partial<PriceRecord>): Promise<ApiResponse<PriceRecord>> =>
  api.post('/prices', data)

export const batchImport = (formData: FormData): Promise<ApiResponse<CSVImportResult>> =>
  api.post('/prices/batch-import', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  })

export const deletePriceRecord = (id: number): Promise<ApiResponse<null>> =>
  api.delete(`/prices/${id}`)