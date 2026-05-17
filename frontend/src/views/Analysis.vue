<template>
  <div class="analysis-page">
    <h1>结果分析</h1>

    <!-- 分析类型切换 -->
    <div class="analysis-tabs">
      <button :class="{ active: viewMode === 'product' }" @click="viewMode = 'product'">单商品分析</button>
      <button :class="{ active: viewMode === 'global' }" @click="viewMode = 'global'; loadGlobalAnalysis()">全局模型分析</button>
    </div>

    <!-- 单商品分析 -->
    <div v-if="viewMode === 'product'" class="product-analysis">
      <div class="controls">
        <select v-model="productId" @change="fetchData">
          <option value="">选择商品</option>
          <option v-for="p in products" :key="p.id" :value="p.id">{{ p.name }}</option>
        </select>
      </div>
      <div v-if="trendData.length" class="chart-box">
        <PriceTrendChart :data="trendData" title="价格趋势" />
      </div>
      <div v-if="comparisonData" class="comparison">
        <h2>多模型预测对比</h2>
        <div class="compare-grid">
          <div v-for="(preds, model) in comparisonData" :key="model" class="model-col">
            <h3>{{ model.toUpperCase() }}</h3>
            <div v-for="p in preds" :key="p.predict_date" class="pred-row">
              <span>{{ p.predict_date }}</span>
              <span class="price">¥{{ p.predicted_price }}</span>
              <span class="range">{{ p.confidence_lower }}-{{ p.confidence_upper }}</span>
            </div>
          </div>
        </div>
      </div>
    </div>

    <!-- 全局模型分析 -->
    <div v-if="viewMode === 'global'" class="global-analysis">
      <div v-if="!globalAnalysis?.exists" class="no-global">
        <p>全局 Transformer 模型不存在</p>
        <p>请先在「模型训练」页面执行全局训练</p>
      </div>

      <div v-if="globalAnalysis?.exists" class="global-content">
        <!-- 总体指标 -->
        <div class="overall-metrics">
          <h2>总体预测效果</h2>
          <div class="metrics-grid">
            <div class="metric-card">
              <span class="label">MAE</span>
              <span class="value">{{ globalAnalysis.overall_metrics?.mae?.toFixed(2) || '-' }}</span>
            </div>
            <div class="metric-card">
              <span class="label">RMSE</span>
              <span class="value">{{ globalAnalysis.overall_metrics?.rmse?.toFixed(2) || '-' }}</span>
            </div>
            <div class="metric-card">
              <span class="label">MAPE</span>
              <span class="value">{{ globalAnalysis.overall_metrics?.mape?.toFixed(2) || '-' }}%</span>
            </div>
            <div class="metric-card">
              <span class="label">R²</span>
              <span class="value">{{ globalAnalysis.overall_metrics?.r2?.toFixed(4) || '-' }}</span>
            </div>
          </div>
          <p class="info">已覆盖 {{ globalAnalysis.num_products }} 个商品</p>
        </div>

        <!-- 预测误差排行榜 -->
        <div class="ranking-section">
          <h2>预测误差排行榜</h2>

          <!-- Top 10 最佳 -->
          <div class="best-products">
            <h3>TOP 10 最佳预测（MAE 最小）</h3>
            <table class="ranking-table">
              <thead>
                <tr><th>商品</th><th>MAE</th><th>RMSE</th><th>样本数</th></tr>
              </thead>
              <tbody>
                <tr v-for="r in globalAnalysis.best_10" :key="r.product_id" class="good">
                  <td>{{ r.product_name }}</td>
                  <td>{{ r.mae.toFixed(2) }}</td>
                  <td>{{ r.rmse.toFixed(2) }}</td>
                  <td>{{ r.samples }}</td>
                </tr>
              </tbody>
            </table>
          </div>

          <!-- Top 10 最差 -->
          <div class="worst-products">
            <h3>TOP 10 需改进（MAE 最大）</h3>
            <table class="ranking-table">
              <thead>
                <tr><th>商品</th><th>MAE</th><th>RMSE</th><th>样本数</th></tr>
              </thead>
              <tbody>
                <tr v-for="r in globalAnalysis.worst_10" :key="r.product_id" class="bad">
                  <td>{{ r.product_name }}</td>
                  <td>{{ r.mae.toFixed(2) }}</td>
                  <td>{{ r.rmse.toFixed(2) }}</td>
                  <td>{{ r.samples }}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted } from 'vue'
import { getProducts } from '../api/products'
import { getTrend, getComparison, getGlobalAnalysis } from '../api/predict'
import PriceTrendChart from '../components/PriceTrendChart.vue'
import type { Product, PriceTrendData, ModelComparison } from '@/types'

interface GlobalAnalysisResult {
  exists: boolean
  num_products?: number
  overall_metrics?: { mae?: number; rmse?: number; mape?: number; r2?: number }
  best_10?: Array<{ product_id: number; product_name: string; mae: number; rmse: number; samples: number }>
  worst_10?: Array<{ product_id: number; product_name: string; mae: number; rmse: number; samples: number }>
  ranking?: Array<{ product_id: number; product_name: string; mae: number; rmse: number; samples: number }>
}

const viewMode = ref<'product' | 'global'>('product')
const products = ref<Product[]>([])
const productId = ref<number | ''>('')
const trendData = ref<PriceTrendData[]>([])
const comparisonData = ref<Record<string, ModelComparison[]> | null>(null)
const globalAnalysis = ref<GlobalAnalysisResult | null>(null)

onMounted(async () => {
  try {
    const r = await getProducts({ limit: 200 })
    products.value = r.data.items
  } catch (e) {
    // ignore
  }
})

async function fetchData() {
  if (!productId.value) return
  try {
    const [tr, cr] = await Promise.all([
      getTrend(Number(productId.value)),
      getComparison(Number(productId.value)),
    ])
    trendData.value = tr.data || []
    comparisonData.value = cr.data || null
  } catch (e) {
    alert(e instanceof Error ? e.message : '请求失败')
  }
}

async function loadGlobalAnalysis() {
  try {
    const r = await getGlobalAnalysis()
    globalAnalysis.value = r.data
  } catch (e) {
    globalAnalysis.value = null
  }
}
</script>

<style scoped>
.analysis-tabs { display: flex; gap: 0; margin: 16px 0; }
.analysis-tabs button { padding: 10px 24px; border: 1px solid #ddd; background: #f5f5f5; cursor: pointer; }
.analysis-tabs button:first-child { border-radius: 8px 0 0 8px; }
.analysis-tabs button:last-child { border-radius: 0 8px 8px 0; }
.analysis-tabs button.active { background: #4fc3f7; color: #fff; border-color: #4fc3f7; }
.controls { margin: 16px 0; }
.controls select { padding: 8px; border: 1px solid #ddd; border-radius: 6px; min-width: 200px; }
.chart-box { background: #fff; border-radius: 8px; padding: 16px; margin: 16px 0; }
.compare-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 16px; }
.model-col { background: #fff; border-radius: 8px; padding: 16px; }
.pred-row { display: flex; justify-content: space-between; font-size: 13px; padding: 6px 0; border-bottom: 1px solid #f0f0f0; }
.price { font-weight: 600; color: #1a1a2e; }
.range { color: #888; }
.no-global { background: #fff3e0; padding: 24px; border-radius: 8px; text-align: center; color: #e65100; }
.no-global p { margin: 8px 0; }
.global-content { padding: 16px 0; }
.overall-metrics { background: #fff; border-radius: 8px; padding: 20px; margin-bottom: 16px; }
.overall-metrics h2 { margin: 0 0 12px 0; }
.metrics-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
.metric-card { background: #e3f2fd; padding: 16px; border-radius: 6px; text-align: center; }
.metric-card .label { font-size: 12px; color: #666; }
.metric-card .value { font-size: 24px; font-weight: 600; color: #1976d2; }
.info { color: #888; font-size: 13px; margin-top: 8px; }
.ranking-section { display: grid; grid-template-columns: repeat(2, 1fr); gap: 16px; }
.ranking-section h2 { margin: 0 0 12px 0; }
.best-products, .worst-products { background: #fff; border-radius: 8px; padding: 16px; }
.best-products h3 { color: #4caf50; margin: 0 0 12px 0; }
.worst-products h3 { color: #f44336; margin: 0 0 12px 0; }
.ranking-table { width: 100%; border-collapse: collapse; }
.ranking-table th, .ranking-table td { padding: 8px; text-align: left; border-bottom: 1px solid #eee; }
.ranking-table th { font-size: 12px; color: #888; }
.ranking-table tr.good { background: #f1f8e9; }
.ranking-table tr.bad { background: #ffebee; }
</style>