import { defineStore } from 'pinia'
import { ref } from 'vue'
import { getProducts } from '../api/products'
import { getPredictions } from '../api/predict'
import type { Product, Prediction } from '../types'

export const useAppStore = defineStore('app', () => {
  const products = ref<Product[]>([])
  const productTotal = ref(0)
  const predictions = ref<Prediction[]>([])
  const loading = ref(false)
  const error = ref<string | null>(null)

  async function fetchProducts(params?: Record<string, unknown>) {
    loading.value = true
    try {
      const res = await getProducts(params)
      products.value = res.data.items
      productTotal.value = res.data.total
    } catch (e) {
      error.value = e instanceof Error ? e.message : '请求失败'
    } finally {
      loading.value = false
    }
  }

  async function fetchPredictions() {
    try {
      const res = await getPredictions()
      predictions.value = res.data || []
    } catch (e) {
      error.value = e instanceof Error ? e.message : '请求失败'
    }
  }

  return {
    products,
    productTotal,
    predictions,
    loading,
    error,
    fetchProducts,
    fetchPredictions,
  }
})