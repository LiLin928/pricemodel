<template>
  <div class="product-detail" v-if="product">
    <router-link to="/products" class="back-link">← 返回列表</router-link>
    <h1>{{ product.name }}</h1>
    <div class="info-grid">
      <div><strong>SKU:</strong> {{ product.sku }}</div>
      <div><strong>品牌:</strong> {{ product.brand }}</div>
      <div><strong>状态:</strong> {{ product.status }}</div>
    </div>
    <PriceTrendChart :data="trendData" title="价格历史趋势" />
    <h2>价格记录</h2>
    <table class="table">
      <thead><tr><th>日期</th><th>进价</th><th>市场价</th><th>订单量</th><th>供应商</th></tr></thead>
      <tbody>
        <tr v-for="r in prices" :key="r.id">
          <td>{{ r.record_date }}</td>
          <td>¥{{ r.purchase_price }}</td>
          <td>{{ r.market_price ? '¥'+r.market_price : '-' }}</td>
          <td>{{ r.order_quantity || '-' }}</td>
          <td>{{ r.supplier_name || '-' }}</td>
        </tr>
      </tbody>
    </table>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted } from 'vue'
import { useRoute } from 'vue-router'
import { getProduct, getProductPrices } from '../api/products'
import { getTrend } from '../api/predict'
import PriceTrendChart from '../components/PriceTrendChart.vue'
import type { Product, PriceRecord, PriceTrendData } from '@/types'

const route = useRoute()
const product = ref<Product | null>(null)
const prices = ref<PriceRecord[]>([])
const trendData = ref<PriceTrendData[]>([])

onMounted(async () => {
  const id = Number(route.params.id)
  try {
    const [pRes, trendRes] = await Promise.all([
      getProduct(id),
      getTrend(id),
    ])
    product.value = pRes.data
    trendData.value = trendRes.data || []
  } catch (e) {
    alert(e instanceof Error ? e.message : '请求失败')
  }
  try {
    const prRes = await getProductPrices(id)
    prices.value = prRes.data || []
  } catch (e) {
    // ignore
  }
})
</script>

<style scoped>
.back-link { color: #4fc3f7; text-decoration: none; display: inline-block; margin-bottom: 12px; }
.info-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; background: #fff; padding: 16px; border-radius: 8px; margin: 16px 0; }
.table { width: 100%; border-collapse: collapse; background: #fff; border-radius: 8px; margin-top: 12px; }
.table th, .table td { padding: 10px 12px; text-align: left; border-bottom: 1px solid #eee; }
</style>