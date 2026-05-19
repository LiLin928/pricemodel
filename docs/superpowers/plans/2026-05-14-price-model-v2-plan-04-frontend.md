# Plan 04: 前端 — Vue 3 SPA 全部页面

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 搭建 Vue 3 + Vite SPA 前端，包含 Router/Layout、API 层、Store、7 个视图页面

**Architecture:** 标准 Vue 3 SPA 结构：Vite 构建 → Vue Router 控制路由 → Pinia 管理状态 → Axios 调用 API → Plotly 渲染图表

**Tech Stack:** Vue 3, Vite, Vue Router 4, Pinia, Axios, Plotly.js

---

## 文件结构

```
frontend/
├── index.html
├── package.json
├── vite.config.js
├── src/
│   ├── main.js
│   ├── App.vue
│   ├── api/
│   │   ├── index.js       # Axios 实例
│   │   ├── products.js
│   │   ├── prices.js
│   │   ├── categories.js
│   │   ├── suppliers.js
│   │   └── predict.js
│   ├── stores/
│   │   └── app.js         # 全局 Store
│   ├── router/
│   │   └── index.js
│   ├── components/
│   │   ├── AppNav.vue
│   │   ├── StatCard.vue
│   │   └── PriceTrendChart.vue
│   └── views/
│       ├── Dashboard.vue
│       ├── Products.vue
│       ├── ProductDetail.vue
│       ├── PriceRecords.vue
│       ├── Predict.vue
│       ├── Analysis.vue
│       └── Suppliers.vue
```

---

### Task 15: 前端脚手架 — package.json / Vite / Router / Axios / Store

**Files:**
- Create: `frontend/package.json`
- Create: `frontend/vite.config.js`
- Create: `frontend/index.html`
- Create: `frontend/src/main.js`
- Create: `frontend/src/App.vue`
- Create: `frontend/src/api/index.js`
- Create: `frontend/src/router/index.js`
- Create: `frontend/src/stores/app.js`

- [ ] **Step 1: package.json**

```json
{
  "name": "pricemodel-frontend",
  "version": "2.0.0",
  "private": true,
  "type": "module",
  "scripts": {
    "dev": "vite",
    "build": "vite build",
    "preview": "vite preview"
  },
  "dependencies": {
    "vue": "^3.4.0",
    "vue-router": "^4.3.0",
    "pinia": "^2.1.0",
    "axios": "^1.7.0",
    "plotly.js-dist-min": "^2.32.0"
  },
  "devDependencies": {
    "@vitejs/plugin-vue": "^5.0.0",
    "vite": "^5.4.0"
  }
}
```

- [ ] **Step 2: vite.config.js**

```javascript
import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

export default defineConfig({
  plugins: [vue()],
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
      },
    },
  },
  build: {
    outDir: 'dist',
  },
})
```

- [ ] **Step 3: index.html**

```html
<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>PriceModel V2 - 价格预测系统</title>
</head>
<body>
  <div id="app"></div>
  <script type="module" src="/src/main.js"></script>
</body>
</html>
```

- [ ] **Step 4: src/main.js**

```javascript
import { createApp } from 'vue'
import { createPinia } from 'pinia'
import App from './App.vue'
import router from './router'

const app = createApp(App)
app.use(createPinia())
app.use(router)
app.mount('#app')
```

- [ ] **Step 5: src/App.vue**

```vue
<template>
  <div class="app-container">
    <AppNav />
    <main class="main-content">
      <router-view />
    </main>
  </div>
</template>

<script setup>
import AppNav from './components/AppNav.vue'
</script>

<style>
* { margin: 0; padding: 0; box-sizing: border-box; }
body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #f5f7fa; color: #333; }
.app-container { display: flex; min-height: 100vh; }
.main-content { flex: 1; padding: 24px; margin-left: 220px; }
@media (max-width: 768px) { .main-content { margin-left: 0; padding: 16px; } }
</style>
```

- [ ] **Step 6: Axios 实例 — api/index.js**

```javascript
import axios from 'axios'

const api = axios.create({
  baseURL: '/api',
  timeout: 120000,  // 2 min for training
  headers: { 'Content-Type': 'application/json' },
})

api.interceptors.response.use(
  response => response.data,
  error => {
    const msg = error.response?.data?.detail || error.message || '请求失败'
    console.error('API Error:', msg)
    return Promise.reject(new Error(msg))
  }
)

export default api
```

- [ ] **Step 7: API 模块**

```javascript
// frontend/src/api/products.js
import api from './index'
export const getProducts = (params) => api.get('/products', { params })
export const getProduct = (id) => api.get(`/products/${id}`)
export const createProduct = (data) => api.post('/products', data)
export const updateProduct = (id, data) => api.put(`/products/${id}`, data)
export const deleteProduct = (id) => api.delete(`/products/${id}`)
export const getProductPrices = (id) => api.get(`/products/${id}/prices`)
export const getProductPredictions = (id) => api.get(`/products/${id}/predictions`)
```

```javascript
// frontend/src/api/categories.js
import api from './index'
export const getCategories = () => api.get('/categories')
export const getCategoryTree = () => api.get('/categories/tree')
export const createCategory = (data) => api.post('/categories', data)
```

```javascript
// frontend/src/api/suppliers.js
import api from './index'
export const getSuppliers = () => api.get('/suppliers')
export const createSupplier = (data) => api.post('/suppliers', data)
export const updateSupplier = (id, data) => api.put(`/suppliers/${id}`, data)
```

```javascript
// frontend/src/api/prices.js
import api from './index'
export const addPriceRecord = (data) => api.post('/prices', data)
export const batchImport = (formData) => api.post('/prices/batch-import', formData, {
  headers: { 'Content-Type': 'multipart/form-data' },
})
export const deletePriceRecord = (id) => api.delete(`/prices/${id}`)
```

```javascript
// frontend/src/api/predict.js
import api from './index'
export const predict = (data) => api.post('/predict', data)
export const multiPredict = (data) => api.post('/predict/multi', data)
export const getModelInfo = (productId, modelType) => api.get(`/models/${productId}/info`, { params: { model_type: modelType } })
export const getPredictions = () => api.get('/predictions')
export const getComparison = (productId) => api.get('/analysis/comparison', { params: { product_id: productId } })
export const getTrend = (productId) => api.get('/analysis/trend', { params: { product_id: productId } })
export const pretrainTransformer = () => api.post('/models/pretrain/transformer')
export const finetuneTransformer = (productId) => api.post(`/models/finetune/${productId}`)
```

- [ ] **Step 8: Vue Router**

```javascript
// frontend/src/router/index.js
import { createRouter, createWebHistory } from 'vue-router'

const routes = [
  { path: '/', name: 'Dashboard', component: () => import('../views/Dashboard.vue'), meta: { title: '概览看板' } },
  { path: '/products', name: 'Products', component: () => import('../views/Products.vue'), meta: { title: '商品管理' } },
  { path: '/products/:id', name: 'ProductDetail', component: () => import('../views/ProductDetail.vue'), meta: { title: '商品详情' } },
  { path: '/prices', name: 'PriceRecords', component: () => import('../views/PriceRecords.vue'), meta: { title: '价格录入' } },
  { path: '/predict', name: 'Predict', component: () => import('../views/Predict.vue'), meta: { title: '预测中心' } },
  { path: '/analysis', name: 'Analysis', component: () => import('../views/Analysis.vue'), meta: { title: '结果分析' } },
  { path: '/suppliers', name: 'Suppliers', component: () => import('../views/Suppliers.vue'), meta: { title: '供应商管理' } },
]

export default createRouter({ history: createWebHistory(), routes })
```

- [ ] **Step 9: Pinia Store**

```javascript
// frontend/src/stores/app.js
import { defineStore } from 'pinia'
import { getProducts } from '../api/products'
import { getPredictions } from '../api/predict'

export const useAppStore = defineStore('app', {
  state: () => ({
    products: [],
    productTotal: 0,
    predictions: [],
    loading: false,
    error: null,
  }),
  actions: {
    async fetchProducts(params) {
      this.loading = true
      try {
        const res = await getProducts(params)
        this.products = res.data.items
        this.productTotal = res.data.total
      } catch (e) { this.error = e.message }
      finally { this.loading = false }
    },
    async fetchPredictions() {
      try {
        const res = await getPredictions()
        this.predictions = res.data || []
      } catch (e) { this.error = e.message }
    },
  },
})
```

- [ ] **Step 10: 安装依赖**

Run:
```bash
cd /d/4-MyProject/PriceModel/frontend
npm install
```

Expected: `node_modules/` created, no errors

- [ ] **Step 11: Commit**

```bash
git add frontend/package.json frontend/vite.config.js frontend/index.html frontend/src/main.js frontend/src/App.vue frontend/src/api/ frontend/src/router/ frontend/src/stores/
git commit -m "feat: scaffold Vue 3 SPA with router, api layer, store"
```

---

### Task 16: 通用组件 — AppNav / StatCard / PriceTrendChart

**Files:**
- Create: `frontend/src/components/AppNav.vue`
- Create: `frontend/src/components/StatCard.vue`
- Create: `frontend/src/components/PriceTrendChart.vue`

- [ ] **Step 1: AppNav.vue — 侧边导航**

```vue
<template>
  <nav class="side-nav">
    <div class="nav-header">
      <h2>PriceModel</h2>
      <p class="subtitle">价格预测系统</p>
    </div>
    <ul class="nav-list">
      <li v-for="item in menuItems" :key="item.path">
        <router-link :to="item.path" class="nav-link" active-class="active">
          <span class="nav-icon">{{ item.icon }}</span>
          <span class="nav-label">{{ item.label }}</span>
        </router-link>
      </li>
    </ul>
  </nav>
</template>

<script setup>
const menuItems = [
  { path: '/', label: '概览看板', icon: '📊' },
  { path: '/products', label: '商品管理', icon: '📦' },
  { path: '/prices', label: '价格录入', icon: '💰' },
  { path: '/predict', label: '预测中心', icon: '🔮' },
  { path: '/analysis', label: '结果分析', icon: '📈' },
  { path: '/suppliers', label: '供应商', icon: '🏭' },
]
</script>

<style scoped>
.side-nav { width: 220px; background: #1a1a2e; color: #fff; position: fixed; top: 0; left: 0; height: 100vh; padding: 20px 0; z-index: 100; }
.nav-header { padding: 0 20px 24px; border-bottom: 1px solid rgba(255,255,255,.1); }
.nav-header h2 { font-size: 20px; }
.subtitle { font-size: 12px; opacity: .6; margin-top: 4px; }
.nav-list { list-style: none; padding: 12px 0; }
.nav-link { display: flex; align-items: center; gap: 10px; padding: 12px 20px; color: rgba(255,255,255,.7); text-decoration: none; transition: .2s; }
.nav-link:hover { background: rgba(255,255,255,.1); color: #fff; }
.nav-link.active { background: rgba(255,255,255,.15); color: #fff; border-right: 3px solid #4fc3f7; }
.nav-icon { font-size: 18px; }
</style>
```

- [ ] **Step 2: StatCard.vue**

```vue
<template>
  <div class="stat-card">
    <div class="stat-label">{{ label }}</div>
    <div class="stat-value">{{ value }}</div>
    <div v-if="sub" class="stat-sub">{{ sub }}</div>
  </div>
</template>

<script setup>
defineProps({ label: String, value: [String, Number], sub: String })
</script>

<style scoped>
.stat-card { background: #fff; border-radius: 12px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,.06); }
.stat-label { font-size: 13px; color: #888; margin-bottom: 8px; }
.stat-value { font-size: 28px; font-weight: 700; color: #1a1a2e; }
.stat-sub { font-size: 12px; color: #aaa; margin-top: 4px; }
</style>
```

- [ ] **Step 3: PriceTrendChart.vue (Plotly 封装)**

```vue
<template>
  <div :ref="el => chartRef = el" style="width:100%;height:400px"></div>
</template>

<script setup>
import { ref, onMounted, watch } from 'vue'

const props = defineProps({
  data: { type: Array, default: () => [] },
  title: { type: String, default: '' },
})

const chartRef = ref(null)

async function render() {
  if (!chartRef.value || !props.data.length) return
  const Plotly = await import('plotly.js-dist-min')
  const traces = [
    {
      x: props.data.map(d => d.date),
      y: props.data.map(d => d.purchase_price),
      type: 'scatter', mode: 'lines+markers',
      name: '进价', line: { color: '#ff6b6b' },
    },
  ]
  if (props.data[0]?.market_price) {
    traces.push({
      x: props.data.map(d => d.date),
      y: props.data.map(d => d.market_price),
      type: 'scatter', mode: 'lines+markers',
      name: '市场价', line: { color: '#4fc3f7', dash: 'dot' },
    })
  }
  const layout = { title: props.title, height: 400, margin: { t: 40, b: 40, l: 60, r: 20 } }
  await Plotly.newPlot(chartRef.value, traces, layout, { responsive: true })
}

onMounted(render)
watch(() => props.data, render, { deep: true })
</script>
```

- [ ] **Step 4: Commit**

```bash
git add frontend/src/components/
git commit -m "feat: add AppNav, StatCard, PriceTrendChart components"
```

---

### Task 17: 视图页面 — Dashboard / Products / ProductDetail

**Files:**
- Create: `frontend/src/views/Dashboard.vue`
- Create: `frontend/src/views/Products.vue`
- Create: `frontend/src/views/ProductDetail.vue`

- [ ] **Step 1: Dashboard.vue — 概览看板**

```vue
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

<script setup>
import { ref, onMounted } from 'vue'
import StatCard from '../components/StatCard.vue'
import PriceTrendChart from '../components/PriceTrendChart.vue'
import api from '../api/index'

const stats = ref({ productCount: 0, predictionCount: 0, avgPrice: null, recordCount: 0 })
const trendData = ref([])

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
      const avg = preds.reduce((s, p) => s + p.predicted_price, 0) / preds.length
      stats.value.avgPrice = avg.toFixed(2)
    }
    // Fetch latest product for chart
    if (stats.value.productCount > 0) {
      const pRes = await api.get('/products', { params: { limit: 5 } })
      if (pRes.data?.items?.length) {
        const lastProd = pRes.data.items[0]
        const tRes = await api.get('/analysis/trend', { params: { product_id: lastProd.id } })
        trendData.value = tRes.data || []
      }
    }
  } catch (e) { console.error(e) }
})
</script>

<style scoped>
.stats-row { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; margin: 20px 0; }
.chart-section { background: #fff; border-radius: 12px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,.06); }
h1 { font-size: 24px; color: #1a1a2e; }
</style>
```

- [ ] **Step 2: Products.vue — 商品管理列表**

```vue
<template>
  <div class="products-page">
    <div class="page-header">
      <h1>商品管理</h1>
      <button class="btn-primary" @click="showForm = true">+ 新增商品</button>
    </div>
    <div class="filters">
      <input v-model="search" placeholder="搜索名称/SKU..." @input="fetchData" />
      <select v-model="categoryId" @change="fetchData"><option value="">全部分类</option></select>
    </div>
    <table class="table">
      <thead><tr><th>名称</th><th>SKU</th><th>品牌</th><th>分类</th><th>状态</th><th>记录数</th><th>操作</th></tr></thead>
      <tbody>
        <tr v-for="p in products" :key="p.id">
          <td><router-link :to="'/products/'+p.id">{{ p.name }}</router-link></td>
          <td>{{ p.sku }}</td><td>{{ p.brand }}</td>
          <td>{{ p.category_name }}</td>
          <td><span :class="'badge-'+p.status">{{ p.status }}</span></td>
          <td>{{ p.price_count }}</td>
          <td><button class="btn-danger btn-sm" @click="handleDelete(p.id)">删除</button></td>
        </tr>
      </tbody>
    </table>
    <div v-if="showForm" class="modal">
      <div class="modal-content">
        <h2>新增商品</h2>
        <form @submit.prevent="handleCreate">
          <input v-model="form.name" placeholder="商品名称" required />
          <input v-model="form.sku" placeholder="SKU" />
          <input v-model="form.brand" placeholder="品牌" />
          <button type="submit" class="btn-primary">保存</button>
          <button type="button" @click="showForm=false">取消</button>
        </form>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue'
import { getProducts, deleteProduct, createProduct } from '../api/products'

const products = ref([])
const search = ref('')
const categoryId = ref('')
const showForm = ref(false)
const form = ref({ name: '', sku: '', brand: '' })

async function fetchData() {
  try {
    const res = await getProducts({ search: search.value, category_id: categoryId.value || undefined })
    products.value = res.data.items
  } catch (e) { alert(e.message) }
}
async function handleDelete(id) {
  if (!confirm('确定删除？')) return
  try { await deleteProduct(id); fetchData() }
  catch (e) { alert(e.message) }
}
async function handleCreate() {
  try { await createProduct(form.value); showForm.value = false; fetchData() }
  catch (e) { alert(e.message) }
}
onMounted(fetchData)
</script>

<style scoped>
.page-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 20px; }
.filters { display: flex; gap: 12px; margin-bottom: 16px; }
.filters input, .filters select { padding: 8px 12px; border: 1px solid #ddd; border-radius: 6px; }
.table { width: 100%; border-collapse: collapse; background: #fff; border-radius: 8px; overflow: hidden; }
.table th, .table td { padding: 12px 16px; text-align: left; border-bottom: 1px solid #eee; }
.btn-primary { background: #4fc3f7; color: #fff; border: none; padding: 8px 16px; border-radius: 6px; cursor: pointer; }
.btn-danger { background: #ff6b6b; color: #fff; border: none; border-radius: 4px; cursor: pointer; }
.btn-sm { padding: 4px 8px; font-size: 12px; }
.modal { position: fixed; top: 0; left: 0; width: 100%; height: 100%; background: rgba(0,0,0,.4); display: flex; align-items: center; justify-content: center; }
.modal-content { background: #fff; padding: 24px; border-radius: 12px; min-width: 400px; }
.modal-content input { display: block; width: 100%; margin-bottom: 12px; padding: 8px; border: 1px solid #ddd; border-radius: 6px; }
</style>
```

- [ ] **Step 3: ProductDetail.vue — 商品详情 + 价格趋势**

```vue
<template>
  <div class="product-detail" v-if="product">
    <router-link to="/products" class="back-link">← 返回列表</router-link>
    <h1>{{ product.name }}</h1>
    <div class="info-grid">
      <div><strong>SKU:</strong> {{ product.sku }}</div>
      <div><strong>品牌:</strong> {{ product.brand }}</div>
      <div><strong>分类:</strong> {{ product.category_name }}</div>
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

<script setup>
import { ref, onMounted } from 'vue'
import { useRoute } from 'vue-router'
import { getProduct } from '../api/products'
import { getProductPrices } from '../api/products'
import { getTrend } from '../api/predict'
import PriceTrendChart from '../components/PriceTrendChart.vue'

const route = useRoute()
const product = ref(null)
const prices = ref([])
const trendData = ref([])

onMounted(async () => {
  const id = route.params.id
  try {
    const [pRes, trendRes] = await Promise.all([
      getProduct(id),
      getTrend(id),
    ])
    product.value = pRes.data
    trendData.value = trendRes.data || []
  } catch (e) { alert(e.message) }
  try {
    const prRes = await getProductPrices(id)
    prices.value = prRes.data || []
  } catch (e) {}
})
</script>

<style scoped>
.back-link { color: #4fc3f7; text-decoration: none; display: inline-block; margin-bottom: 12px; }
.info-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; background: #fff; padding: 16px; border-radius: 8px; margin: 16px 0; }
.table { width: 100%; border-collapse: collapse; background: #fff; border-radius: 8px; margin-top: 12px; }
.table th, .table td { padding: 10px 12px; text-align: left; border-bottom: 1px solid #eee; }
</style>
```

- [ ] **Step 4: Commit**

```bash
git add frontend/src/views/Dashboard.vue frontend/src/views/Products.vue frontend/src/views/ProductDetail.vue
git commit -m "feat: add Dashboard, Products, ProductDetail views"
```

---

### Task 18: 视图页面 — PriceRecords / Predict / Analysis / Suppliers

**Files:**
- Create: `frontend/src/views/PriceRecords.vue`
- Create: `frontend/src/views/Predict.vue`
- Create: `frontend/src/views/Analysis.vue`
- Create: `frontend/src/views/Suppliers.vue`

- [ ] **Step 1: PriceRecords.vue — 价格录入 + CSV 导入**

```vue
<template>
  <div class="prices-page">
    <h1>价格录入</h1>
    <div class="tabs">
      <button :class="{active: tab==='form'}" @click="tab='form'">手动录入</button>
      <button :class="{active: tab==='csv'}" @click="tab='csv'">CSV 批量导入</button>
    </div>

    <div v-if="tab==='form'" class="form-section">
      <form @submit.prevent="handleSubmit">
        <select v-model="form.product_id" required><option value="">选择商品</option><option v-for="p in products" :key="p.id" :value="p.id">{{ p.name }}</option></select>
        <input v-model="form.record_date" type="month" required />
        <input v-model="form.purchase_price" type="number" step="0.01" placeholder="进价" required />
        <input v-model="form.market_price" type="number" step="0.01" placeholder="市场价" />
        <input v-model="form.order_quantity" type="number" placeholder="订单数量" />
        <input v-model="form.shipping_cost" type="number" step="0.01" placeholder="运费" />
        <button type="submit" class="btn-primary">提交</button>
      </form>
    </div>

    <div v-else class="csv-section">
      <input type="file" accept=".csv" @change="handleFile" />
      <div v-if="importResult" class="import-result">
        <p>共计 {{ importResult.total_rows }} 行，成功 {{ importResult.success_rows }}，失败 {{ importResult.failed_rows }}</p>
        <div v-for="e in importResult.errors" :key="e.row" class="error-item">第 {{ e.row }} 行: {{ e.field }} - {{ e.reason }}</div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue'
import { getProducts } from '../api/products'
import { addPriceRecord, batchImport } from '../api/prices'

const tab = ref('form')
const products = ref([])
const form = ref({ product_id: '', record_date: '', purchase_price: '', market_price: '', order_quantity: '', shipping_cost: '' })
const importResult = ref(null)

onMounted(async () => {
  try { const r = await getProducts({ limit: 200 }); products.value = r.data.items } catch (e) {}
})

async function handleSubmit() {
  try {
    const d = { ...form.value, record_date: form.value.record_date + '-01' }
    await addPriceRecord(d)
    alert('添加成功'); form.value = { product_id: '', record_date: '', purchase_price: '', market_price: '', order_quantity: '', shipping_cost: '' }
  } catch (e) { alert(e.message) }
}

async function handleFile(e) {
  const file = e.target.files[0]
  if (!file) return
  const fd = new FormData()
  fd.append('file', file)
  try {
    const r = await batchImport(fd)
    importResult.value = r.data
  } catch (e) { alert(e.message) }
}
</script>

<style scoped>
.tabs { display: flex; gap: 0; margin: 16px 0; }
.tabs button { padding: 8px 24px; border: 1px solid #ddd; background: #f5f5f5; cursor: pointer; }
.tabs button.active { background: #4fc3f7; color: #fff; border-color: #4fc3f7; }
.form-section form { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; background: #fff; padding: 20px; border-radius: 8px; }
.form-section input, .form-section select { padding: 8px; border: 1px solid #ddd; border-radius: 6px; }
.btn-primary { background: #4fc3f7; color: #fff; border: none; padding: 8px 16px; border-radius: 6px; cursor: pointer; }
.import-result { margin-top: 16px; }
.error-item { color: #ff6b6b; font-size: 13px; padding: 4px 0; }
</style>
```

- [ ] **Step 2: Predict.vue — 预测中心（核心页面）**

```vue
<template>
  <div class="predict-page">
    <h1>预测中心</h1>
    <div class="predict-form">
      <select v-model="productId"><option value="">选择商品</option><option v-for="p in products" :key="p.id" :value="p.id">{{ p.name }}</option></select>
      <div class="model-select">
        <label v-for="m in models" :key="m.value">
          <input type="checkbox" :value="m.value" v-model="selectedModels" /> {{ m.label }}
        </label>
      </div>
      <button @click="handlePredict" :disabled="loading" class="btn-primary">{{ loading ? '预测中...' : '开始预测' }}</button>
    </div>

    <div v-if="error" class="error-box">{{ error }}</div>

    <div v-if="results.length" class="results">
      <h2>预测结果</h2>
      <div class="result-cards">
        <div v-for="r in results" :key="r.model_type" class="card">
          <h3>{{ r.model_type.toUpperCase() }}</h3>
          <div v-if="r.error" class="error">{{ r.error }}</div>
          <template v-else>
            <div class="price">¥{{ r.predicted_price }}</div>
            <div class="range">区间: ¥{{ r.confidence_lower }} ~ ¥{{ r.confidence_upper }}</div>
            <div v-if="r.feature_importance" class="importance">
              <div v-for="(v, k) in r.feature_importance" :key="k" class="imp-item">
                <span>{{ k }}</span><span>{{ typeof v === 'number' ? v.toFixed(4) : v }}</span>
              </div>
            </div>
          </template>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue'
import { getProducts } from '../api/products'
import { predict, multiPredict } from '../api/predict'

const products = ref([])
const productId = ref('')
const selectedModels = ref(['prophet', 'lgbm', 'transformer'])
const results = ref([])
const loading = ref(false)
const error = ref('')
const models = [
  { value: 'prophet', label: 'Prophet 时间序列' },
  { value: 'lgbm', label: 'LightGBM 多因子' },
  { value: 'transformer', label: 'Transformer 深度' },
]

onMounted(async () => {
  try { const r = await getProducts({ limit: 200 }); products.value = r.data.items } catch (e) {}
})

async function handlePredict() {
  if (!productId.value) return alert('请选择商品')
  if (!selectedModels.value.length) return alert('请选择至少一个模型')
  loading.value = true; error.value = ''; results.value = []
  try {
    const r = await multiPredict({ product_id: Number(productId.value), model_types: selectedModels.value })
    results.value = r.data || []
  } catch (e) { error.value = e.message }
  finally { loading.value = false }
}
</script>

<style scoped>
.predict-form { background: #fff; padding: 20px; border-radius: 8px; margin: 16px 0; display: flex; gap: 16px; flex-wrap: wrap; align-items: flex-end; }
.predict-form select { padding: 8px; border: 1px solid #ddd; border-radius: 6px; min-width: 200px; }
.model-select { display: flex; gap: 12px; align-items: center; }
.model-select label { cursor: pointer; }
.btn-primary { background: #4fc3f7; color: #fff; border: none; padding: 10px 24px; border-radius: 6px; cursor: pointer; }
.btn-primary:disabled { opacity: .6; }
.error-box { background: #ffe0e0; color: #d32f2f; padding: 12px; border-radius: 6px; margin: 12px 0; }
.result-cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px; margin-top: 12px; }
.card { background: #fff; border-radius: 8px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,.06); }
.price { font-size: 32px; font-weight: 700; color: #1a1a2e; margin: 8px 0; }
.range { color: #888; font-size: 13px; }
.importance { margin-top: 12px; border-top: 1px solid #eee; padding-top: 8px; }
.imp-item { display: flex; justify-content: space-between; font-size: 12px; color: #666; padding: 2px 0; }
</style>
```

- [ ] **Step 3: Analysis.vue — 结果分析**

```vue
<template>
  <div class="analysis-page">
    <h1>结果分析</h1>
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
</template>

<script setup>
import { ref, onMounted } from 'vue'
import { getProducts } from '../api/products'
import { getTrend, getComparison } from '../api/predict'
import PriceTrendChart from '../components/PriceTrendChart.vue'

const products = ref([])
const productId = ref('')
const trendData = ref([])
const comparisonData = ref(null)

onMounted(async () => {
  try { const r = await getProducts({ limit: 200 }); products.value = r.data.items } catch (e) {}
})

async function fetchData() {
  if (!productId.value) return
  try {
    const [tr, cr] = await Promise.all([
      getTrend(productId.value),
      getComparison(productId.value),
    ])
    trendData.value = tr.data || []
    comparisonData.value = cr.data || null
  } catch (e) { alert(e.message) }
}
</script>

<style scoped>
.controls { margin: 16px 0; }
.controls select { padding: 8px; border: 1px solid #ddd; border-radius: 6px; min-width: 200px; }
.chart-box { background: #fff; border-radius: 8px; padding: 16px; margin: 16px 0; }
.compare-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 16px; }
.model-col { background: #fff; border-radius: 8px; padding: 16px; }
.pred-row { display: flex; justify-content: space-between; font-size: 13px; padding: 6px 0; border-bottom: 1px solid #f0f0f0; }
.price { font-weight: 600; color: #1a1a2e; }
.range { color: #888; }
</style>
```

- [ ] **Step 4: Suppliers.vue — 供应商管理**

```vue
<template>
  <div class="suppliers-page">
    <div class="page-header">
      <h1>供应商管理</h1>
      <button class="btn-primary" @click="showForm=true">+ 新增</button>
    </div>
    <table class="table">
      <thead><tr><th>名称</th><th>区域</th><th>等级</th><th>联系方式</th><th>操作</th></tr></thead>
      <tbody>
        <tr v-for="s in suppliers" :key="s.id">
          <td>{{ s.name }}</td><td>{{ s.region || '-' }}</td>
          <td><span :class="'tier-'+s.tier">{{ s.tier }}</span></td>
          <td>{{ s.contact || '-' }}</td>
          <td><button class="btn-danger btn-sm" @click="handleDelete(s.id)">删除</button></td>
        </tr>
      </tbody>
    </table>
    <div v-if="showForm" class="modal">
      <div class="modal-content">
        <h2>新增供应商</h2>
        <form @submit.prevent="handleCreate">
          <input v-model="form.name" placeholder="名称" required />
          <input v-model="form.region" placeholder="区域" />
          <select v-model="form.tier"><option value="A">A</option><option value="B">B</option><option value="C">C</option></select>
          <button type="submit" class="btn-primary">保存</button>
          <button type="button" @click="showForm=false">取消</button>
        </form>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue'
import { getSuppliers, createSupplier } from '../api/suppliers'

const suppliers = ref([])
const showForm = ref(false)
const form = ref({ name: '', region: '', tier: 'B' })

onMounted(async () => {
  try { const r = await getSuppliers(); suppliers.value = r.data || [] } catch (e) {}
})

async function handleCreate() {
  try { await createSupplier(form.value); showForm.value = false; const r = await getSuppliers(); suppliers.value = r.data || [] }
  catch (e) { alert(e.message) }
}
</script>

<style scoped>
.page-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 20px; }
.table { width: 100%; border-collapse: collapse; background: #fff; border-radius: 8px; }
.table th, .table td { padding: 12px 16px; text-align: left; border-bottom: 1px solid #eee; }
.btn-primary { background: #4fc3f7; color: #fff; border: none; padding: 8px 16px; border-radius: 6px; cursor: pointer; }
.btn-danger { background: #ff6b6b; color: #fff; border: none; border-radius: 4px; cursor: pointer; }
.btn-sm { padding: 4px 8px; font-size: 12px; }
.tier-A { background: #e8f5e9; color: #2e7d32; padding: 2px 8px; border-radius: 4px; }
.tier-B { background: #fff3e0; color: #ef6c00; padding: 2px 8px; border-radius: 4px; }
.tier-C { background: #fbe9e7; color: #c62828; padding: 2px 8px; border-radius: 4px; }
.modal { position: fixed; top: 0; left: 0; width: 100%; height: 100%; background: rgba(0,0,0,.4); display: flex; align-items: center; justify-content: center; }
.modal-content { background: #fff; padding: 24px; border-radius: 12px; min-width: 400px; }
.modal-content input, .modal-content select { display: block; width: 100%; margin-bottom: 12px; padding: 8px; border: 1px solid #ddd; border-radius: 6px; }
</style>
```

- [ ] **Step 5: 验证前端构建**

Run:
```bash
cd /d/4-MyProject/PriceModel/frontend
npx vite build 2>&1 || echo 'BUILD_CHECK_FAILED (expected if Plotly missing)'
```

Expected: Build completes or reports warnings about missing dependencies (Plotly loads dynamically)

- [ ] **Step 6: Commit**

```bash
git add frontend/src/views/PriceRecords.vue frontend/src/views/Predict.vue frontend/src/views/Analysis.vue frontend/src/views/Suppliers.vue
git commit -m "feat: add PriceRecords, Predict, Analysis, Suppliers views"
```
