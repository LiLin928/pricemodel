<template>
  <div class="training-page">
    <h1>模型训练</h1>

    <!-- 训练状态概览 -->
    <div class="status-overview">
      <h3>训练状态概览</h3>
      <div class="stats-grid">
        <div class="stat-item">
          <span class="label">商品总数</span>
          <span class="value">{{ status?.total_products || 0 }}</span>
        </div>
        <div class="stat-item">
          <span class="label">Prophet 已训练</span>
          <span class="value trained">{{ status?.trained_counts?.prophet || 0 }}</span>
        </div>
        <div class="stat-item">
          <span class="label">LightGBM 已训练</span>
          <span class="value trained">{{ status?.trained_counts?.lgbm || 0 }}</span>
        </div>
        <div class="stat-item">
          <span class="label">Transformer 已训练</span>
          <span class="value trained">{{ status?.trained_counts?.transformer || 0 }}</span>
        </div>
      </div>
      <button class="btn-refresh" @click="loadStatus">刷新状态</button>
    </div>

    <!-- 模型训练页签 -->
    <div class="tabs">
      <button :class="{ active: tab === 'prophet' }" @click="tab = 'prophet'">
        Prophet 时间序列
      </button>
      <button :class="{ active: tab === 'lgbm' }" @click="tab = 'lgbm'">
        LightGBM 多因子
      </button>
      <button :class="{ active: tab === 'transformer' }" @click="tab = 'transformer'">
        Transformer 深度
      </button>
    </div>

    <!-- Prophet 训练 -->
    <div v-if="tab === 'prophet'" class="training-section">
      <h2>Prophet 时间序列预测</h2>
      <p class="desc">基于 Facebook Prophet，适合捕捉趋势和季节性波动。每个商品需单独训练。</p>

      <!-- 批量训练 -->
      <div class="batch-section">
        <h4>批量训练</h4>
        <p class="batch-desc">一键为所有商品训练 Prophet 模型（训练时间较长）</p>
        <button
          class="btn-batch"
          :disabled="batchTraining['prophet']"
          @click="batchTrainProphet"
        >
          {{ batchTraining['prophet'] ? '批量训练中...' : '批量训练所有商品' }}
        </button>
      </div>

      <!-- 单商品训练 -->
      <div class="single-section">
        <h4>单商品训练</h4>
        <select v-model="productId" @change="loadModelStatus">
          <option value="">选择商品</option>
          <option v-for="p in products" :key="p.id" :value="p.id">{{ p.name }}</option>
        </select>

        <div class="status-box" v-if="modelStatus['prophet']">
          <span :class="modelStatus['prophet'].is_trained ? 'trained' : 'untrained'">
            {{ modelStatus['prophet'].is_trained ? '✓ 已训练' : '○ 未训练' }}
          </span>
          <span v-if="modelStatus['prophet'].model_version" class="version">
            版本: {{ modelStatus['prophet'].model_version }}
          </span>
        </div>

        <div class="metrics" v-if="modelStatus['prophet']?.metrics?.mae">
          <div class="metric-item"><span class="label">MAE:</span><span class="value">{{ modelStatus['prophet'].metrics.mae?.toFixed(2) }}</span></div>
          <div class="metric-item"><span class="label">MAPE:</span><span class="value">{{ modelStatus['prophet'].metrics.mape?.toFixed(2) }}%</span></div>
          <div class="metric-item"><span class="label">R²:</span><span class="value">{{ modelStatus['prophet'].metrics.r2?.toFixed(4) }}</span></div>
        </div>

        <div class="actions">
          <button class="btn-primary" :disabled="!productId || training['prophet']" @click="trainProphetModel">
            {{ training['prophet'] ? '训练中...' : '训练此商品' }}
          </button>
          <button class="btn-secondary" v-if="modelStatus['prophet']?.is_trained" @click="deleteModel('prophet')">删除模型</button>
        </div>
      </div>
    </div>

    <!-- LightGBM 训练 -->
    <div v-if="tab === 'lgbm'" class="training-section">
      <h2>LightGBM 多因子预测</h2>
      <p class="desc">基于梯度提升树，利用多维度特征进行预测。使用全局统一模型，商品 ID 作为类别特征区分。</p>

      <!-- 全局模型状态 -->
      <div class="global-status" v-if="globalLGBMStatus?.exists">
        <h4>全局模型状态</h4>
        <div class="global-info">
          <span class="info-item">已覆盖商品: {{ globalLGBMStatus.num_products }}</span>
          <span class="info-item">总样本数: {{ globalLGBMStatus.total_samples }}</span>
          <span class="info-item">版本: {{ globalLGBMStatus.model_version }}</span>
          <span class="info-item">最后训练: {{ formatDate(globalLGBMStatus.last_training_time) }}</span>
        </div>
        <div class="global-metrics" v-if="globalLGBMStatus.metrics?.overall">
          <span>MAE: {{ globalLGBMStatus.metrics.overall.mae?.toFixed(2) }}</span>
          <span>RMSE: {{ globalLGBMStatus.metrics.overall.rmse?.toFixed(2) }}</span>
          <span>MAPE: {{ globalLGBMStatus.metrics.overall.mape?.toFixed(2) }}%</span>
          <span>R²: {{ globalLGBMStatus.metrics.overall.r2?.toFixed(4) }}</span>
        </div>
      </div>

      <!-- 全量训练 -->
      <div class="pretrain-section">
        <h4>全局全量训练</h4>
        <p class="batch-desc">训练全局 LightGBM 模型，覆盖所有商品（推荐首次使用时执行）</p>
        <button class="btn-batch" :disabled="globalLGBMTraining" @click="trainGlobalLGBM">
          {{ globalLGBMTraining ? '训练中...' : '开始全局训练' }}
        </button>
      </div>

      <!-- 增量更新 -->
      <div class="batch-section" v-if="globalLGBMStatus?.exists">
        <h4>增量更新</h4>
        <p class="batch-desc">基于新数据增量更新全局模型（LightGBM 支持 warm_start）</p>
        <select v-model.number="lgbmIncrementalEpochs" style="margin-bottom: 8px;">
          <option :value="5">5 rounds</option>
          <option :value="10">10 rounds</option>
          <option :value="20">20 rounds</option>
        </select>
        <button class="btn-batch" :disabled="lgbmIncrementalUpdating" @click="incrementalUpdateLGBM">
          {{ lgbmIncrementalUpdating ? '更新中...' : '执行增量更新' }}
        </button>
      </div>

      <!-- Legacy 单商品训练（可选） -->
      <div class="single-section">
        <h4>单商品训练（遗留模式）</h4>
        <p class="batch-desc" style="color: #999;">此模式为旧版单商品训练，推荐使用全局模型</p>
        <select v-model="productId" @change="loadModelStatus">
          <option value="">选择商品</option>
          <option v-for="p in products" :key="p.id" :value="p.id">{{ p.name }}</option>
        </select>

        <div class="status-box" v-if="modelStatus['lgbm']">
          <span :class="modelStatus['lgbm'].is_trained ? 'trained' : 'untrained'">
            {{ modelStatus['lgbm'].is_trained ? '✓ 已训练' : '○ 未训练' }}
          </span>
        </div>

        <div class="metrics" v-if="modelStatus['lgbm']?.metrics?.mae">
          <div class="metric-item"><span class="label">MAE:</span><span class="value">{{ modelStatus['lgbm'].metrics.mae?.toFixed(2) }}</span></div>
          <div class="metric-item"><span class="label">MAPE:</span><span class="value">{{ modelStatus['lgbm'].metrics.mape?.toFixed(2) }}%</span></div>
          <div class="metric-item"><span class="label">R²:</span><span class="value">{{ modelStatus['lgbm'].metrics.r2?.toFixed(4) }}</span></div>
        </div>

        <div class="actions">
          <button class="btn-primary" :disabled="!productId || training['lgbm']" @click="trainLGBMModel">
            {{ training['lgbm'] ? '训练中...' : '训练此商品' }}
          </button>
          <button class="btn-secondary" v-if="modelStatus['lgbm']?.is_trained" @click="deleteModel('lgbm')">删除模型</button>
        </div>
      </div>
    </div>

    <!-- Transformer 训练 -->
    <div v-if="tab === 'transformer'" class="training-section">
      <h2>Transformer 深度学习预测</h2>
      <p class="desc">基于注意力机制的深度神经网络。使用全局统一模型，通过商品 Embedding 区分不同商品。</p>

      <!-- 全局模型状态 -->
      <div class="global-status" v-if="globalStatus?.exists">
        <h4>全局模型状态</h4>
        <div class="global-info">
          <span class="info-item">已覆盖商品: {{ globalStatus.num_products }}</span>
          <span class="info-item">总样本数: {{ globalStatus.total_samples }}</span>
          <span class="info-item">版本: {{ globalStatus.model_version }}</span>
          <span class="info-item">最后训练: {{ formatDate(globalStatus.last_training_time) }}</span>
        </div>
        <div class="global-metrics" v-if="globalStatus.metrics?.overall">
          <span>MAE: {{ globalStatus.metrics.overall.mae?.toFixed(2) }}</span>
          <span>RMSE: {{ globalStatus.metrics.overall.rmse?.toFixed(2) }}</span>
          <span>MAPE: {{ globalStatus.metrics.overall.mape?.toFixed(2) }}%</span>
          <span>R²: {{ globalStatus.metrics.overall.r2?.toFixed(4) }}</span>
        </div>
      </div>

      <!-- 全量训练 -->
      <div class="pretrain-section">
        <h4>全局全量训练</h4>
        <p class="batch-desc">训练全局 Transformer 模型，覆盖所有商品（推荐首次使用时执行）</p>
        <button class="btn-batch" :disabled="globalTraining" @click="trainGlobalTransformer">
          {{ globalTraining ? '训练中...' : '开始全局训练' }}
        </button>
      </div>

      <!-- 增量更新 -->
      <div class="batch-section" v-if="globalStatus?.exists">
        <h4>增量更新</h4>
        <p class="batch-desc">基于新数据增量更新全局模型，扩展 embedding 表支持新商品</p>
        <div class="increment-options">
          <label>
            <input type="checkbox" v-model="freezeEmbedding" />
            冻结 Embedding 层
          </label>
          <select v-model.number="incrementalEpochs" style="margin-left: 12px;">
            <option :value="5">5 epochs</option>
            <option :value="10">10 epochs</option>
            <option :value="20">20 epochs</option>
          </select>
        </div>
        <button class="btn-batch" :disabled="incrementalUpdating" @click="incrementalUpdateTransformer" style="margin-top: 8px;">
          {{ incrementalUpdating ? '更新中...' : '执行增量更新' }}
        </button>
      </div>

      <!-- Legacy 单商品训练（可选） -->
      <div class="single-section">
        <h4>单商品训练（遗留模式）</h4>
        <p class="batch-desc" style="color: #999;">此模式为旧版单商品训练，推荐使用全局模型</p>
        <select v-model="productId" @change="loadModelStatus">
          <option value="">选择商品</option>
          <option v-for="p in products" :key="p.id" :value="p.id">{{ p.name }}</option>
        </select>

        <div class="status-box" v-if="modelStatus['transformer']">
          <span :class="modelStatus['transformer'].is_trained ? 'trained' : 'untrained'">
            {{ modelStatus['transformer'].is_trained ? '✓ 已训练' : '○ 未训练' }}
          </span>
        </div>

        <div class="metrics" v-if="modelStatus['transformer']?.metrics?.mae">
          <div class="metric-item"><span class="label">MAE:</span><span class="value">{{ modelStatus['transformer'].metrics.mae?.toFixed(2) }}</span></div>
          <div class="metric-item"><span class="label">MAPE:</span><span class="value">{{ modelStatus['transformer'].metrics.mape?.toFixed(2) }}%</span></div>
          <div class="metric-item"><span class="label">R²:</span><span class="value">{{ modelStatus['transformer'].metrics.r2?.toFixed(4) }}</span></div>
        </div>

        <div class="actions">
          <button class="btn-primary" :disabled="!productId || training['transformer']" @click="trainTransformerModel">
            {{ training['transformer'] ? '训练中...' : '训练此商品' }}
          </button>
          <button class="btn-secondary" v-if="modelStatus['transformer']?.is_trained" @click="deleteModel('transformer')">删除模型</button>
        </div>
      </div>
    </div>

    <!-- 结果提示 -->
    <div v-if="batchResult" class="result-box">
      <p>批量训练完成：成功 {{ batchResult.success }}，失败 {{ batchResult.failed }}</p>
      <div v-if="batchResult.errors?.length" class="errors">
        <p v-for="e in batchResult.errors.slice(0, 5)" :key="e.product_id" class="error-item">
          {{ e.name }}: {{ e.reason }}
        </p>
      </div>
    </div>

    <div v-if="error" class="error-box">{{ error }}</div>
    <div v-if="successMsg" class="success-box">{{ successMsg }}</div>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted, watch } from 'vue'
import { getProducts } from '../api/products'
import {
  getTrainingStatus,
  getProductModels,
  batchTrain,
  trainProphet,
  trainLGBM,
  trainTransformer,
  trainGlobalTransformer as trainGlobalTransformerApi,
  trainGlobalLGBM as trainGlobalLGBMApi,
  incrementalUpdateTransformer as incrementalUpdateTransformerApi,
  incrementalUpdateLGBM as incrementalUpdateLGBMApi,
  getGlobalTransformerStatus,
  getGlobalLGBMStatus,
  deleteModel as deleteModelApi,
} from '../api/training'
import type { Product, ProductModelStatus, TrainingStatus, BatchTrainResult } from '@/types'

interface GlobalModelStatus {
  exists: boolean
  num_products?: number
  total_samples?: number
  model_version?: string
  last_training_time?: string
  metrics?: {
    overall?: { mae?: number; rmse?: number; mape?: number; r2?: number }
    per_product?: Record<string, { mae?: number; rmse?: number }>
  }
}

const tab = ref<'prophet' | 'lgbm' | 'transformer'>('prophet')
const products = ref<Product[]>([])
const productId = ref<number | ''>('')
const status = ref<TrainingStatus | null>(null)
const modelStatus = ref<Record<string, ProductModelStatus>>({})
const training = ref<Record<string, boolean>>({ prophet: false, lgbm: false, transformer: false })
const batchTraining = ref<Record<string, boolean>>({ prophet: false, lgbm: false, transformer: false })
const globalTraining = ref(false)
const incrementalUpdating = ref(false)
const globalStatus = ref<GlobalModelStatus | null>(null)
const freezeEmbedding = ref(true)
const incrementalEpochs = ref(10)
const globalLGBMTraining = ref(false)
const lgbmIncrementalUpdating = ref(false)
const globalLGBMStatus = ref<GlobalModelStatus | null>(null)
const lgbmIncrementalEpochs = ref(5)
const batchResult = ref<BatchTrainResult | null>(null)
const error = ref('')
const successMsg = ref('')

onMounted(async () => {
  try {
    const r = await getProducts({ limit: 500 })
    products.value = r.data.items
    await loadStatus()
    await loadGlobalStatus()
  } catch (e) {
    // ignore
  }
})

// Load global status when tab changes
watch(tab, async (newTab) => {
  if (newTab === 'transformer') {
    await loadGlobalStatus()
  } else if (newTab === 'lgbm') {
    await loadGlobalLGBMStatus()
  }
})

async function loadStatus() {
  error.value = ''
  try {
    const r = await getTrainingStatus()
    status.value = r.data
  } catch (e) {
    error.value = '获取状态失败'
  }
}

async function loadGlobalStatus() {
  try {
    const r = await getGlobalTransformerStatus()
    globalStatus.value = r.data
  } catch (e) {
    globalStatus.value = null
  }
}

async function loadGlobalLGBMStatus() {
  try {
    const r = await getGlobalLGBMStatus()
    globalLGBMStatus.value = r.data
  } catch (e) {
    globalLGBMStatus.value = null
  }
}

function formatDate(dateStr: string | undefined): string {
  if (!dateStr) return '-'
  try {
    const d = new Date(dateStr)
    return d.toLocaleString('zh-CN')
  } catch {
    return dateStr
  }
}

async function loadModelStatus() {
  if (!productId.value) return
  modelStatus.value = {}
  try {
    const r = await getProductModels(Number(productId.value))
    for (const m of r.data) {
      modelStatus.value[m.model_type] = m
    }
  } catch (e) {
    // ignore
  }
}

async function batchTrainProphet() {
  batchTraining.value['prophet'] = true
  batchResult.value = null
  error.value = ''
  try {
    const r = await batchTrain('prophet', 100)
    batchResult.value = r.data
    await loadStatus()
  } catch (e) {
    error.value = e instanceof Error ? e.message : '批量训练失败'
  } finally {
    batchTraining.value['prophet'] = false
  }
}

async function trainGlobalTransformer() {
  globalTraining.value = true
  error.value = ''
  successMsg.value = ''
  try {
    const r = await trainGlobalTransformerApi()
    successMsg.value = `全局训练完成！覆盖 ${r.data.num_products} 个商品，MAPE: ${r.data.metrics?.overall?.mape?.toFixed(2)}%`
    await loadGlobalStatus()
    await loadStatus()
  } catch (e) {
    error.value = e instanceof Error ? e.message : '全局训练失败'
  } finally {
    globalTraining.value = false
  }
}

async function trainGlobalLGBM() {
  globalLGBMTraining.value = true
  error.value = ''
  successMsg.value = ''
  try {
    const r = await trainGlobalLGBMApi()
    successMsg.value = `全局训练完成！覆盖 ${r.data.num_products} 个商品，MAPE: ${r.data.metrics?.overall?.mape?.toFixed(2)}%`
    await loadGlobalLGBMStatus()
    await loadStatus()
  } catch (e) {
    error.value = e instanceof Error ? e.message : '全局训练失败'
  } finally {
    globalLGBMTraining.value = false
  }
}

async function incrementalUpdateTransformer() {
  incrementalUpdating.value = true
  error.value = ''
  successMsg.value = ''
  try {
    const r = await incrementalUpdateTransformerApi(freezeEmbedding.value, incrementalEpochs.value)
    successMsg.value = `增量更新完成！影响商品: ${r.data.affected_products?.length || 0}`
    await loadGlobalStatus()
  } catch (e) {
    error.value = e instanceof Error ? e.message : '增量更新失败'
  } finally {
    incrementalUpdating.value = false
  }
}

async function incrementalUpdateLGBM() {
  lgbmIncrementalUpdating.value = true
  error.value = ''
  successMsg.value = ''
  try {
    const r = await incrementalUpdateLGBMApi(lgbmIncrementalEpochs.value)
    successMsg.value = `增量更新完成！新商品: ${r.data.new_products?.length || 0}`
    await loadGlobalLGBMStatus()
  } catch (e) {
    error.value = e instanceof Error ? e.message : '增量更新失败'
  } finally {
    lgbmIncrementalUpdating.value = false
  }
}

async function trainProphetModel() {
  if (!productId.value) return
  training.value['prophet'] = true
  error.value = ''
  successMsg.value = ''
  try {
    const r = await trainProphet(Number(productId.value))
    successMsg.value = `训练完成！MAPE: ${r.data.metrics.mape?.toFixed(2)}%`
    await loadModelStatus()
    await loadStatus()
  } catch (e) {
    error.value = e instanceof Error ? e.message : '训练失败'
  } finally {
    training.value['prophet'] = false
  }
}

async function trainLGBMModel() {
  if (!productId.value) return
  training.value['lgbm'] = true
  error.value = ''
  successMsg.value = ''
  try {
    const r = await trainLGBM(Number(productId.value))
    successMsg.value = `训练完成！MAPE: ${r.data.metrics.mape?.toFixed(2)}%`
    await loadModelStatus()
    await loadStatus()
  } catch (e) {
    error.value = e instanceof Error ? e.message : '训练失败'
  } finally {
    training.value['lgbm'] = false
  }
}

async function trainTransformerModel() {
  if (!productId.value) return
  training.value['transformer'] = true
  error.value = ''
  successMsg.value = ''
  try {
    const r = await trainTransformer(Number(productId.value))
    successMsg.value = `训练完成！MAPE: ${r.data.metrics.mape?.toFixed(2)}%`
    await loadModelStatus()
    await loadStatus()
  } catch (e) {
    error.value = e instanceof Error ? e.message : '训练失败'
  } finally {
    training.value['transformer'] = false
  }
}

async function deleteModel(modelType: string) {
  if (!productId.value) return
  if (!confirm(`确定删除 ${modelType} 模型？`)) return
  try {
    await deleteModelApi(Number(productId.value), modelType)
    successMsg.value = `${modelType} 模型已删除`
    await loadModelStatus()
    await loadStatus()
  } catch (e) {
    error.value = e instanceof Error ? e.message : '删除失败'
  }
}
</script>

<style scoped>
.training-page { padding: 20px; max-width: 900px; }
.status-overview { background: #fff; padding: 20px; border-radius: 8px; margin: 16px 0; }
.status-overview h3 { margin: 0 0 12px 0; }
.stats-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
.stat-item { display: flex; flex-direction: column; background: #f5f5f5; padding: 12px; border-radius: 6px; }
.stat-item .label { font-size: 12px; color: #888; }
.stat-item .value { font-size: 24px; font-weight: 600; }
.stat-item .value.trained { color: #4caf50; }
.btn-refresh { background: #f0f0f0; border: 1px solid #ddd; padding: 6px 12px; border-radius: 4px; cursor: pointer; margin-top: 12px; }
.tabs { display: flex; gap: 0; margin: 16px 0; }
.tabs button { padding: 12px 32px; border: 1px solid #ddd; background: #f5f5f5; cursor: pointer; font-size: 14px; }
.tabs button:first-child { border-radius: 8px 0 0 8px; }
.tabs button:last-child { border-radius: 0 8px 8px 0; }
.tabs button.active { background: #4fc3f7; color: #fff; border-color: #4fc3f7; }
.training-section { background: #fff; padding: 24px; border-radius: 8px; }
.training-section h2 { margin: 0 0 8px 0; }
.desc { color: #666; margin-bottom: 16px; }
.batch-section, .pretrain-section, .single-section { border-top: 1px solid #eee; padding-top: 16px; margin-top: 16px; }
.batch-section h4, .pretrain-section h4, .single-section h4 { margin: 0 0 8px 0; color: #333; }
.batch-desc { color: #888; font-size: 13px; margin-bottom: 12px; }
.btn-batch { background: #ff9800; color: #fff; border: none; padding: 10px 20px; border-radius: 6px; cursor: pointer; }
.btn-batch:disabled { opacity: 0.6; cursor: not-allowed; }
.single-section select { padding: 8px; border: 1px solid #ddd; border-radius: 6px; min-width: 200px; margin-bottom: 12px; }
.status-box { display: flex; gap: 16px; margin: 8px 0; }
.trained { color: #4caf50; font-weight: 500; }
.untrained { color: #999; }
.version { color: #888; font-size: 12px; }
.metrics { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; background: #f8f8f8; padding: 10px; border-radius: 6px; margin: 8px 0; }
.metric-item { display: flex; flex-direction: column; }
.metric-item .label { font-size: 11px; color: #888; }
.metric-item .value { font-size: 14px; font-weight: 500; }
.actions { display: flex; gap: 12px; margin-top: 12px; }
.btn-primary { background: #4fc3f7; color: #fff; border: none; padding: 10px 24px; border-radius: 6px; cursor: pointer; }
.btn-primary:disabled { opacity: 0.6; cursor: not-allowed; }
.btn-secondary { background: #f0f0f0; color: #333; border: 1px solid #ddd; padding: 10px 24px; border-radius: 6px; cursor: pointer; }
.result-box { background: #e3f2fd; padding: 12px; border-radius: 6px; margin: 12px 0; }
.result-box p { margin: 0; }
.errors { margin-top: 8px; }
.error-item { color: #d32f2f; font-size: 12px; margin: 2px 0; }
.error-box { background: #ffe0e0; color: #d32f2f; padding: 12px; border-radius: 6px; margin: 12px 0; }
.success-box { background: #e8f5e9; color: #2e7d32; padding: 12px; border-radius: 6px; margin: 12px 0; }
.success { color: #4caf50; font-size: 12px; margin-top: 8px; }
.global-status { background: #e3f2fd; padding: 16px; border-radius: 6px; margin-bottom: 16px; }
.global-status h4 { margin: 0 0 8px 0; color: #1976d2; }
.global-info { display: flex; gap: 16px; flex-wrap: wrap; margin-bottom: 8px; }
.info-item { font-size: 13px; color: #333; }
.global-metrics { display: flex; gap: 12px; background: #fff; padding: 8px 12px; border-radius: 4px; }
.global-metrics span { font-size: 12px; color: #666; }
.increment-options { display: flex; align-items: center; margin-top: 8px; }
.increment-options label { font-size: 13px; color: #666; }
.increment-options select { padding: 4px 8px; border: 1px solid #ddd; border-radius: 4px; }
</style>