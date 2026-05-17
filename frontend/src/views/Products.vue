<template>
  <div class="products-page">
    <div class="page-header">
      <h1>商品管理</h1>
      <button class="btn-primary" @click="showForm = true">+ 新增商品</button>
    </div>
    <div class="filters">
      <input v-model="search" placeholder="搜索名称/SKU..." @input="fetchData" />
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

<script setup lang="ts">
import { ref, onMounted } from 'vue'
import { getProducts, deleteProduct, createProduct } from '../api/products'
import type { Product } from '@/types'

const products = ref<Product[]>([])
const search = ref('')
const showForm = ref(false)
const form = ref({ name: '', sku: '', brand: '' })

async function fetchData() {
  try {
    const res = await getProducts({ search: search.value })
    products.value = res.data.items
  } catch (e) {
    alert(e instanceof Error ? e.message : '请求失败')
  }
}

async function handleDelete(id: number) {
  if (!confirm('确定删除？')) return
  try {
    await deleteProduct(id)
    fetchData()
  } catch (e) {
    alert(e instanceof Error ? e.message : '请求失败')
  }
}

async function handleCreate() {
  try {
    await createProduct(form.value)
    showForm.value = false
    fetchData()
  } catch (e) {
    alert(e instanceof Error ? e.message : '请求失败')
  }
}

onMounted(fetchData)
</script>

<style scoped>
.page-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 20px; }
.filters { display: flex; gap: 12px; margin-bottom: 16px; }
.filters input { padding: 8px 12px; border: 1px solid #ddd; border-radius: 6px; }
.table { width: 100%; border-collapse: collapse; background: #fff; border-radius: 8px; overflow: hidden; }
.table th, .table td { padding: 12px 16px; text-align: left; border-bottom: 1px solid #eee; }
.btn-primary { background: #4fc3f7; color: #fff; border: none; padding: 8px 16px; border-radius: 6px; cursor: pointer; }
.btn-danger { background: #ff6b6b; color: #fff; border: none; border-radius: 4px; cursor: pointer; }
.btn-sm { padding: 4px 8px; font-size: 12px; }
.badge-active { color: #2e7d32; }
.modal { position: fixed; top: 0; left: 0; width: 100%; height: 100%; background: rgba(0,0,0,.4); display: flex; align-items: center; justify-content: center; }
.modal-content { background: #fff; padding: 24px; border-radius: 12px; min-width: 400px; }
.modal-content input { display: block; width: 100%; margin-bottom: 12px; padding: 8px; border: 1px solid #ddd; border-radius: 6px; }
</style>