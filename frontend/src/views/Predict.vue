<template>
  <div class="predict-page">
    <h1>预测中心</h1>

    <!-- 商品选择 -->
    <div class="predict-form">
      <select v-model="productId" @change="loadModelStatus">
        <option value="">选择商品</option>
        <option v-for="p in products" :key="p.id" :value="p.id">{{ p.name }}</option>
      </select>
    </div>

    <!-- 模型状态显示 -->
    <div v-if="productId && modelStatus.length" class="model-status">
      <h3>模型状态</h3>
      <div class="status-grid">
        <div v-for="m in modelStatus" :key="m.model_type" class="status-item">
          <span :class="m.is_trained ? 'trained' : 'untrained'">
            {{ m.is_trained ? '✓' : '○' }} {{ getModelLabel(m.model_type) }}
          </span>
          <span v-if="m.is_trained && m.metrics?.mape" class="mape">
            MAPE: {{ m.metrics.mape.toFixed(2) }}%
          </span>
        </div>
      </div>
    </div>

    <!-- 模型选择 -->
    <div class="model-select-section">
      <h3>选择预测模型</h3>
      <div class="model-select">
        <label v-for="m in models" :key="m.value">
          <input type="checkbox" :value="m.value" v-model="selectedModels" />
          <span :class="isModelTrained(m.value) ? 'trained-label' : ''">
            {{ m.label }}
          </span>
          <span v-if="!isModelTrained(m.value)" class="warn">(需训练)</span>
        </label>
      </div>
      <button @click="handlePredict" :disabled="loading || !productId" class="btn-primary">
        {{ loading ? '预测中...' : '开始预测' }}
      </button>
    </div>

    <div v-if="error" class="error-box">{{ error }}</div>

    <!-- 预测结果 -->
    <div v-if="results.length" class="results">
      <h2>预测结果</h2>
      <div class="result-cards">
        <div v-for="r in results" :key="r.model_type" class="card">
          <h3>{{ getModelLabel(r.model_type) }}</h3>
          <div v-if="r.error" class="error">{{ r.error }}</div>
          <template v-else>
            <div class="price">¥{{ r.predicted_price }}</div>
            <div class="range">置信区间: ¥{{ r.confidence_lower }} ~ ¥{{ r.confidence_upper }}</div>
            <div v-if="r.using_trained" class="trained-badge">使用已训练模型</div>
            <div v-else class="new-badge">新训练模型</div>
          </template>
        </div>
      </div>
    </div>

    <!-- 跳转训练页面提示 -->
    <div v-if="productId && untrainedCount > 0" class="training-tip">
      <p>有 {{ untrainedCount }} 个模型未训练，建议先去</p>
      <router-link to="/training" class="link">模型训练页面</router-link>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted, computed } from 'vue'
import { getProducts } from '../api/products'
import { multiPredict } from '../api/predict'
import { getProductModels } from '../api/training'
import type { Product, PredictionResult, ProductModelStatus } from '@/types'

interface ModelOption {
  value: string
  label: string
}

const products = ref<Product[]>([])
const productId = ref<number | ''>('')
const selectedModels = ref<string[]>(['prophet', 'lgbm', 'transformer'])
const modelStatus = ref<ProductModelStatus[]>([])
const results = ref<PredictionResult[]>([])
const loading = ref(false)
const error = ref('')
const models: ModelOption[] = [
  { value: 'prophet', label: 'Prophet 时间序列' },
  { value: 'lgbm', label: 'LightGBM 多因子' },
  { value: 'transformer', label: 'Transformer 深度' },
]

const untrainedCount = computed(() => {
  return selectedModels.value.filter(m => !isModelTrained(m)).length
})

onMounted(async () => {
  try {
    const r = await getProducts({ limit: 200 })
    products.value = r.data.items
  } catch (e) {
    // ignore
  }
})

async function loadModelStatus() {
  if (!productId.value) return
  modelStatus.value = []
  try {
    const r = await getProductModels(Number(productId.value))
    modelStatus.value = r.data
  } catch (e) {
    // ignore
  }
}

function getModelLabel(type: string): string {
  const m = models.find(x => x.value === type)
  return m?.label || type
}

function isModelTrained(type: string): boolean {
  const m = modelStatus.value.find(x => x.model_type === type)
  return m?.is_trained || false
}

async function handlePredict() {
  if (!productId.value) {
    alert('请选择商品')
    return
  }
  if (!selectedModels.value.length) {
    alert('请选择至少一个模型')
    return
  }
  loading.value = true
  error.value = ''
  results.value = []
  try {
    const r = await multiPredict({
      product_id: Number(productId.value),
      model_types: selectedModels.value,
    })
    results.value = r.data || []
  } catch (e) {
    error.value = e instanceof Error ? e.message : '请求失败'
  } finally {
    loading.value = false
  }
}
</script>

<style scoped>
.predict-form { background: #fff; padding: 20px; border-radius: 8px; margin: 16px 0; }
.predict-form select { padding: 8px; border: 1px solid #ddd; border-radius: 6px; min-width: 200px; }
.model-status { background: #f8f8f8; padding: 16px; border-radius: 8px; margin: 12px 0; }
.model-status h3 { margin: 0 0 12px 0; font-size: 14px; color: #666; }
.status-grid { display: flex; gap: 16px; flex-wrap: wrap; }
.status-item { display: flex; flex-direction: column; gap: 4px; }
.trained { color: #4caf50; font-weight: 500; }
.untrained { color: #999; }
.mape { font-size: 12px; color: #888; }
.model-select-section { background: #fff; padding: 20px; border-radius: 8px; margin: 16px 0; }
.model-select-section h3 { margin: 0 0 12px 0; }
.model-select { display: flex; gap: 12px; align-items: center; margin-bottom: 16px; }
.model-select label { cursor: pointer; }
.trained-label { color: #4caf50; }
.warn { color: #ff9800; font-size: 12px; }
.btn-primary { background: #4fc3f7; color: #fff; border: none; padding: 10px 24px; border-radius: 6px; cursor: pointer; }
.btn-primary:disabled { opacity: .6; }
.error-box { background: #ffe0e0; color: #d32f2f; padding: 12px; border-radius: 6px; margin: 12px 0; }
.result-cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px; margin-top: 12px; }
.card { background: #fff; border-radius: 8px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,.06); }
.card h3 { margin: 0 0 12px 0; }
.price { font-size: 32px; font-weight: 700; color: #1a1a2e; margin: 8px 0; }
.range { color: #888; font-size: 13px; }
.trained-badge { background: #e8f5e9; color: #4caf50; padding: 4px 8px; border-radius: 4px; font-size: 12px; margin-top: 8px; display: inline-block; }
.new-badge { background: #fff3e0; color: #ff9800; padding: 4px 8px; border-radius: 4px; font-size: 12px; margin-top: 8px; display: inline-block; }
.training-tip { background: #fff8e1; padding: 12px; border-radius: 6px; margin: 12px 0; display: flex; align-items: center; gap: 8px; }
.link { color: #4fc3f7; text-decoration: underline; }
</style>