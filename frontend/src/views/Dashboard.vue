<template>
  <div class="dashboard">
    <h1>概览看板</h1>
    <div class="stats-row">
      <StatCard label="商品总数" :value="stats.productCount" />
      <StatCard label="本月预测" :value="stats.predictionCount" />
      <StatCard label="最新预测均价" :value="stats.avgPrice ? '¥' + stats.avgPrice : '-'" />
      <StatCard label="价格记录" :value="stats.recordCount" />
    </div>
    <div class="chart-section">
      <PriceTrendChart :data="trendData" title="最近价格趋势" />
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted } from 'vue'
import StatCard from '../components/StatCard.vue'
import PriceTrendChart from '../components/PriceTrendChart.vue'
import api from '../api/index'
import type { PriceTrendData } from '@/types'

interface Stats {
  productCount: number
  predictionCount: number
  avgPrice: string | null
  recordCount: number
}

const stats = ref<Stats>({ productCount: 0, predictionCount: 0, avgPrice: null, recordCount: 0 })
const trendData = ref<PriceTrendData[]>([])

onMounted(async () => {
  try {
    const [prodRes, predRes] = await Promise.all([
      api.get('/products', { params: { limit: 1 } }),
      api.get('/predictions'),
    ])
    stats.value.productCount = prodRes.data?.total || 0
    const preds = predRes.data || []
    stats.value.predictionCount = preds.length
    if (preds.length) {
      const avg = preds.reduce((s: number, p: { predicted_price: number }) => s + p.predicted_price, 0) / preds.length
      stats.value.avgPrice = avg.toFixed(2)
    }
    if (stats.value.productCount > 0) {
      const pRes = await api.get('/products', { params: { limit: 5 } })
      if (pRes.data?.items?.length) {
        const lastProd = pRes.data.items[0]
        const tRes = await api.get('/analysis/trend', { params: { product_id: lastProd.id } })
        trendData.value = tRes.data || []
      }
    }
  } catch (e) {
    console.error(e)
  }
})
</script>

<style scoped>
.stats-row { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; margin: 20px 0; }
.chart-section { background: #fff; border-radius: 12px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,.06); }
h1 { font-size: 24px; color: #1a1a2e; }
</style>