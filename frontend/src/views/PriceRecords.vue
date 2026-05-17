<template>
  <div class="prices-page">
    <h1>价格录入</h1>
    <div class="tabs">
      <button :class="{active: tab==='form'}" @click="tab='form'">手动录入</button>
      <button :class="{active: tab==='csv'}" @click="tab='csv'">CSV 批量导入</button>
    </div>

    <div v-if="tab==='form'" class="form-section">
      <form @submit.prevent="handleSubmit">
        <select v-model="form.product_id" required>
          <option value="">选择商品</option>
          <option v-for="p in products" :key="p.id" :value="p.id">{{ p.name }}</option>
        </select>
        <input v-model="form.record_date" type="month" required />
        <input v-model.number="form.purchase_price" type="number" step="0.01" placeholder="进价" required />
        <input v-model.number="form.market_price" type="number" step="0.01" placeholder="市场价" />
        <input v-model.number="form.order_quantity" type="number" placeholder="订单数量" />
        <input v-model.number="form.shipping_cost" type="number" step="0.01" placeholder="运费" />
        <button type="submit" class="btn-primary">提交</button>
      </form>
    </div>

    <div v-else class="csv-section">
      <input type="file" accept=".csv" @change="handleFileSelect" />
      <button
        v-if="selectedFile"
        class="btn-primary import-btn"
        @click="executeImport"
        :disabled="importing"
      >
        {{ importing ? '导入中...' : '开始导入' }}
      </button>
      <p v-if="selectedFile" class="file-info">已选择: {{ selectedFile.name }}</p>
      <div v-if="importResult" class="import-result">
        <p class="result-summary">
          导入完成：成功 <span class="success-count">{{ importResult.success_rows }}</span> 条，
          失败 <span class="fail-count">{{ importResult.failed_rows }}</span> 条
        </p>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted } from 'vue'
import { getProducts } from '../api/products'
import { addPriceRecord, batchImport } from '../api/prices'
import type { Product, CSVImportResult } from '@/types'

const tab = ref<'form' | 'csv'>('form')
const products = ref<Product[]>([])
const form = ref({
  product_id: '' as string | number,
  record_date: '',
  purchase_price: '' as number | '',
  market_price: '' as number | '',
  order_quantity: '' as number | '',
  shipping_cost: '' as number | '',
})
const importResult = ref<CSVImportResult | null>(null)
const selectedFile = ref<File | null>(null)
const importing = ref(false)

onMounted(async () => {
  try {
    const r = await getProducts({ limit: 200 })
    products.value = r.data.items
  } catch (e) {
    // ignore
  }
})

async function handleSubmit() {
  try {
    const d = {
      product_id: Number(form.value.product_id),
      record_date: form.value.record_date + '-01',
      purchase_price: Number(form.value.purchase_price),
      market_price: form.value.market_price ? Number(form.value.market_price) : undefined,
      order_quantity: form.value.order_quantity ? Number(form.value.order_quantity) : undefined,
      shipping_cost: form.value.shipping_cost ? Number(form.value.shipping_cost) : undefined,
    }
    await addPriceRecord(d)
    alert('添加成功')
    form.value = { product_id: '', record_date: '', purchase_price: '', market_price: '', order_quantity: '', shipping_cost: '' }
  } catch (e) {
    alert(e instanceof Error ? e.message : '请求失败')
  }
}

function handleFileSelect(e: Event) {
  const target = e.target as HTMLInputElement
  const file = target.files?.[0]
  selectedFile.value = file || null
  importResult.value = null
}

async function executeImport() {
  if (!selectedFile.value) return
  importing.value = true
  const fd = new FormData()
  fd.append('file', selectedFile.value)
  try {
    const r = await batchImport(fd)
    importResult.value = r.data
  } catch (e) {
    alert(e instanceof Error ? e.message : '请求失败')
  } finally {
    importing.value = false
  }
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
.result-summary { font-size: 16px; font-weight: 500; }
.success-count { color: #4caf50; font-weight: bold; }
.fail-count { color: #ff6b6b; font-weight: bold; }
.import-btn { margin: 12px 0; }
.file-info { color: #666; font-size: 13px; margin: 8px 0; }
.btn-primary:disabled { opacity: 0.6; cursor: not-allowed; }
</style>