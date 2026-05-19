<!--
预测中心页面

【页面功能】
这是商品价格预测的核心页面，用户可以：
1. 选择商品
2. 选择预测模型
3. 执行价格预测
4. 查看预测结果

【主要组件】
- 商品选择下拉框
- 模型状态显示区
- 模型选择复选框
- 预测结果展示卡片

【交互流程】
1. 页面加载时获取商品列表
2. 用户选择商品后自动加载模型状态
3. 用户勾选要使用的模型
4. 点击"开始预测"按钮执行预测
5. 展示预测结果和置信区间
-->
<template>
  <div class="predict-page">
    <!-- 页面标题 -->
    <h1>预测中心</h1>

    <!-- ============================================================ -->
    <!-- 商品选择区域 -->
    <!-- ============================================================ -->
    <div class="predict-form">
      <!-- 商品下拉选择框
           - v-model: 双向绑定选中的商品ID
           - @change: 选择商品后触发加载模型状态
      -->
      <select v-model="productId" @change="loadModelStatus">
        <option value="">选择商品</option>
        <!-- 遍历商品列表，显示商品名称 -->
        <option v-for="p in products" :key="p.id" :value="p.id">{{ p.name }}</option>
      </select>
    </div>

    <!-- ============================================================ -->
    <!-- 模型状态显示区域 -->
    <!-- ============================================================ -->
    <!-- 仅当选择了商品且有模型状态数据时显示 -->
    <div v-if="productId && modelStatus.length" class="model-status">
      <h3>模型状态</h3>
      <div class="status-grid">
        <!-- 遍历每个模型的状态 -->
        <div v-for="m in modelStatus" :key="m.model_type" class="status-item">
          <!-- 已训练显示绿色勾，未训练显示空心圆 -->
          <span :class="m.is_trained ? 'trained' : 'untrained'">
            {{ m.is_trained ? '✓' : '○' }} {{ getModelLabel(m.model_type) }}
          </span>
          <!-- 显示 MAPE 指标（平均绝对百分比误差） -->
          <span v-if="m.is_trained && m.metrics?.mape" class="mape">
            MAPE: {{ m.metrics.mape.toFixed(2) }}%
          </span>
        </div>
      </div>
    </div>

    <!-- ============================================================ -->
    <!-- 模型选择区域 -->
    <!-- ============================================================ -->
    <div class="model-select-section">
      <h3>选择预测模型</h3>
      <div class="model-select">
        <!-- 模型复选框列表
             - 用户可以同时选择多个模型进行对比预测
        -->
        <label v-for="m in models" :key="m.value">
          <input type="checkbox" :value="m.value" v-model="selectedModels" />
          <!-- 已训练的模型显示绿色标签 -->
          <span :class="isModelTrained(m.value) ? 'trained-label' : ''">
            {{ m.label }}
          </span>
          <!-- 未训练的模型显示警告提示 -->
          <span v-if="!isModelTrained(m.value)" class="warn">(需训练)</span>
        </label>
      </div>
      <!-- 预测按钮
           - 没有选择商品或正在预测时禁用
      -->
      <button @click="handlePredict" :disabled="loading || !productId" class="btn-primary">
        {{ loading ? '预测中...' : '开始预测' }}
      </button>
    </div>

    <!-- 错误提示框 -->
    <div v-if="error" class="error-box">{{ error }}</div>

    <!-- ============================================================ -->
    <!-- 预测结果展示区域 -->
    <!-- ============================================================ -->
    <div v-if="results.length" class="results">
      <h2>预测结果</h2>
      <div class="result-cards">
        <!-- 每个模型的预测结果卡片 -->
        <div v-for="r in results" :key="r.model_type" class="card">
          <h3>{{ getModelLabel(r.model_type) }}</h3>
          <!-- 预测失败显示错误信息 -->
          <div v-if="r.error" class="error">{{ r.error }}</div>
          <!-- 预测成功显示结果 -->
          <template v-else>
            <!-- 预测价格（主要结果） -->
            <div class="price">¥{{ r.predicted_price }}</div>
            <!-- 置信区间（价格可能范围） -->
            <div class="range">置信区间: ¥{{ r.confidence_lower }} ~ ¥{{ r.confidence_upper }}</div>
            <!-- 模型状态标记 -->
            <div v-if="r.using_trained" class="trained-badge">使用已训练模型</div>
            <div v-else class="new-badge">新训练模型</div>
          </template>
        </div>
      </div>
    </div>

    <!-- ============================================================ -->
    <!-- 训练提示区域 -->
    <!-- ============================================================ -->
    <!-- 如果有未训练的模型，提示用户去训练 -->
    <div v-if="productId && untrainedCount > 0" class="training-tip">
      <p>有 {{ untrainedCount }} 个模型未训练，建议先去</p>
      <router-link to="/training" class="link">模型训练页面</router-link>
    </div>
  </div>
</template>

<script setup lang="ts">
/**
 * 预测中心页面逻辑
 *
 * 【主要功能】
 * 1. 加载商品列表
 * 2. 加载选中商品的模型状态
 * 3. 执行多模型预测
 * 4. 展示预测结果
 *
 * 【Vue 3 Composition API】
 * 使用 <script setup> 语法糖，自动暴露变量和函数给模板
 */

// Vue 响应式 API
import { ref, onMounted, computed } from 'vue'

// API 调用函数
import { getProducts } from '../api/products'        // 获取商品列表
import { multiPredict } from '../api/predict'        // 多模型预测
import { getProductModels } from '../api/training'   // 获取商品模型状态

// TypeScript 类型定义
import type { Product, PredictionResult, ProductModelStatus } from '@/types'

/**
 * 模型选项接口定义
 * 定义下拉选择中每个模型的选项格式
 */
interface ModelOption {
  value: string   // 模型类型标识符（发送给后端）
  label: string   // 显示给用户的标签
}

// ============================================================
// 响应式状态变量
// ============================================================

/** 商品列表（从后端获取的所有商品） */
const products = ref<Product[]>([])

/** 当前选中的商品ID（空字符串表示未选择） */
const productId = ref<number | ''>('')

/** 用户选中的模型列表（默认全选） */
const selectedModels = ref<string[]>(['prophet', 'lgbm', 'transformer'])

/** 当前商品的模型状态列表（是否已训练、评估指标等） */
const modelStatus = ref<ProductModelStatus[]>([])

/** 预测结果列表 */
const results = ref<PredictionResult[]>([])

/** 加载状态标志 */
const loading = ref(false)

/** 错误信息 */
const error = ref('')

/**
 * 可选的模型列表
 * 包含模型标识符和显示名称
 *
 * 【模型说明】
 * - prophet: 单商品模型，需要为每个商品单独训练
 * - lgbm: 全局模型，一个模型服务所有商品
 * - transformer: 全局模型，一个模型服务所有商品
 */
const models: ModelOption[] = [
  { value: 'prophet', label: 'Prophet 时间序列' },
  { value: 'lgbm', label: 'LightGBM 全局' },
  { value: 'transformer', label: 'Transformer 全局' },
]

// ============================================================
// 计算属性
// ============================================================

/**
 * 计算未训练模型的数量
 * 用于提示用户哪些模型需要先训练
 */
const untrainedCount = computed(() => {
  return selectedModels.value.filter(m => !isModelTrained(m)).length
})

// ============================================================
// 生命周期钩子
// ============================================================

/**
 * 组件挂载时加载商品列表
 */
onMounted(async () => {
  try {
    const r = await getProducts({ limit: 200 })
    products.value = r.data.items
  } catch (e) {
    // 加载失败时静默处理
  }
})

// ============================================================
// 方法定义
// ============================================================

/**
 * 加载选中商品的模型状态
 * 当用户选择商品后自动调用
 */
async function loadModelStatus() {
  if (!productId.value) return

  modelStatus.value = []
  try {
    const r = await getProductModels(Number(productId.value))
    modelStatus.value = r.data
  } catch (e) {
    // 加载失败时静默处理
  }
}

/**
 * 根据模型类型获取显示标签
 * @param type 模型类型标识符
 * @returns 显示给用户的标签
 */
function getModelLabel(type: string): string {
  const m = models.find(x => x.value === type)
  return m?.label || type
}

/**
 * 检查模型是否已训练
 * @param type 模型类型标识符
 * @returns 是否已训练
 */
function isModelTrained(type: string): boolean {
  const m = modelStatus.value.find(x => x.model_type === type)
  return m?.is_trained || false
}

/**
 * 处理预测按钮点击
 * 验证输入并调用预测API
 */
async function handlePredict() {
  // 验证：必须选择商品
  if (!productId.value) {
    alert('请选择商品')
    return
  }

  // 验证：必须选择至少一个模型
  if (!selectedModels.value.length) {
    alert('请选择至少一个模型')
    return
  }

  // 设置加载状态
  loading.value = true
  error.value = ''
  results.value = []

  try {
    // 调用多模型预测 API
    const r = await multiPredict({
      product_id: Number(productId.value),
      model_types: selectedModels.value,
    })
    results.value = r.data || []
  } catch (e) {
    // 处理错误
    error.value = e instanceof Error ? e.message : '请求失败'
  } finally {
    // 无论成功失败都取消加载状态
    loading.value = false
  }
}
</script>

<style scoped>
/**
 * 预测中心页面样式
 *
 * 【布局说明】
 * - 使用 Flexbox 和 CSS Grid 进行布局
 * - 响应式设计，适配不同屏幕尺寸
 * - scoped 属性确保样式只作用于当前组件
 */

/* 预测表单区域 */
.predict-form {
  background: #fff;
  padding: 20px;
  border-radius: 8px;
  margin: 16px 0;
}

/* 商品下拉选择框样式 */
.predict-form select {
  padding: 8px;
  border: 1px solid #ddd;
  border-radius: 6px;
  min-width: 200px;
}

/* 模型状态显示区域 */
.model-status {
  background: #f8f8f8;
  padding: 16px;
  border-radius: 8px;
  margin: 12px 0;
}

.model-status h3 {
  margin: 0 0 12px 0;
  font-size: 14px;
  color: #666;
}

/* 状态网格布局 */
.status-grid {
  display: flex;
  gap: 16px;
  flex-wrap: wrap;
}

.status-item {
  display: flex;
  flex-direction: column;
  gap: 4px;
}

/* 已训练模型样式（绿色） */
.trained {
  color: #4caf50;
  font-weight: 500;
}

/* 未训练模型样式（灰色） */
.untrained {
  color: #999;
}

/* MAPE 指标样式 */
.mape {
  font-size: 12px;
  color: #888;
}

/* 模型选择区域 */
.model-select-section {
  background: #fff;
  padding: 20px;
  border-radius: 8px;
  margin: 16px 0;
}

.model-select-section h3 {
  margin: 0 0 12px 0;
}

/* 模型选择框布局 */
.model-select {
  display: flex;
  gap: 12px;
  align-items: center;
  margin-bottom: 16px;
}

.model-select label {
  cursor: pointer;
}

/* 已训练模型的标签样式 */
.trained-label {
  color: #4caf50;
}

/* 警告提示样式 */
.warn {
  color: #ff9800;
  font-size: 12px;
}

/* 主按钮样式 */
.btn-primary {
  background: #4fc3f7;
  color: #fff;
  border: none;
  padding: 10px 24px;
  border-radius: 6px;
  cursor: pointer;
}

/* 禁用状态按钮 */
.btn-primary:disabled {
  opacity: .6;
}

/* 错误提示框 */
.error-box {
  background: #ffe0e0;
  color: #d32f2f;
  padding: 12px;
  border-radius: 6px;
  margin: 12px 0;
}

/* 预测结果卡片网格布局 */
.result-cards {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
  gap: 16px;
  margin-top: 12px;
}

/* 预测结果卡片样式 */
.card {
  background: #fff;
  border-radius: 8px;
  padding: 20px;
  box-shadow: 0 2px 8px rgba(0,0,0,.06);
}

.card h3 {
  margin: 0 0 12px 0;
}

/* 预测价格样式（大字体突出显示） */
.price {
  font-size: 32px;
  font-weight: 700;
  color: #1a1a2e;
  margin: 8px 0;
}

/* 置信区间样式 */
.range {
  color: #888;
  font-size: 13px;
}

/* "已训练模型"徽章 */
.trained-badge {
  background: #e8f5e9;
  color: #4caf50;
  padding: 4px 8px;
  border-radius: 4px;
  font-size: 12px;
  margin-top: 8px;
  display: inline-block;
}

/* "新训练模型"徽章 */
.new-badge {
  background: #fff3e0;
  color: #ff9800;
  padding: 4px 8px;
  border-radius: 4px;
  font-size: 12px;
  margin-top: 8px;
  display: inline-block;
}

/* 训练提示区域 */
.training-tip {
  background: #fff8e1;
  padding: 12px;
  border-radius: 6px;
  margin: 12px 0;
  display: flex;
  align-items: center;
  gap: 8px;
}

/* 链接样式 */
.link {
  color: #4fc3f7;
  text-decoration: underline;
}
</style>