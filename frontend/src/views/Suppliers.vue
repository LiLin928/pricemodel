<template>
  <div class="suppliers-page">
    <div class="page-header">
      <h1>供应商管理</h1>
      <button class="btn-primary" @click="showForm=true">+ 新增</button>
    </div>
    <table class="table">
      <thead><tr><th>名称</th><th>区域</th><th>等级</th><th>联系方式</th></tr></thead>
      <tbody>
        <tr v-for="s in suppliers" :key="s.id">
          <td>{{ s.name }}</td><td>{{ s.region || '-' }}</td>
          <td><span :class="'tier-'+s.tier">{{ s.tier }}</span></td>
          <td>{{ s.contact || '-' }}</td>
        </tr>
      </tbody>
    </table>
    <div v-if="showForm" class="modal">
      <div class="modal-content">
        <h2>新增供应商</h2>
        <form @submit.prevent="handleCreate">
          <input v-model="form.name" placeholder="名称" required />
          <input v-model="form.region" placeholder="区域" />
          <select v-model="form.tier">
            <option value="A">A</option>
            <option value="B">B</option>
            <option value="C">C</option>
          </select>
          <button type="submit" class="btn-primary">保存</button>
          <button type="button" @click="showForm=false">取消</button>
        </form>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted } from 'vue'
import { getSuppliers, createSupplier } from '../api/suppliers'
import type { Supplier } from '@/types'

const suppliers = ref<Supplier[]>([])
const showForm = ref(false)
const form = ref({ name: '', region: '', tier: 'B' as string })

onMounted(async () => {
  try {
    const r = await getSuppliers()
    suppliers.value = r.data || []
  } catch (e) {
    // ignore
  }
})

async function handleCreate() {
  try {
    await createSupplier(form.value)
    showForm.value = false
    const r = await getSuppliers()
    suppliers.value = r.data || []
  } catch (e) {
    alert(e instanceof Error ? e.message : '请求失败')
  }
}
</script>

<style scoped>
.page-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 20px; }
.table { width: 100%; border-collapse: collapse; background: #fff; border-radius: 8px; }
.table th, .table td { padding: 12px 16px; text-align: left; border-bottom: 1px solid #eee; }
.btn-primary { background: #4fc3f7; color: #fff; border: none; padding: 8px 16px; border-radius: 6px; cursor: pointer; }
.tier-A { background: #e8f5e9; color: #2e7d32; padding: 2px 8px; border-radius: 4px; }
.tier-B { background: #fff3e0; color: #ef6c00; padding: 2px 8px; border-radius: 4px; }
.tier-C { background: #fbe9e7; color: #c62828; padding: 2px 8px; border-radius: 4px; }
.modal { position: fixed; top: 0; left: 0; width: 100%; height: 100%; background: rgba(0,0,0,.4); display: flex; align-items: center; justify-content: center; }
.modal-content { background: #fff; padding: 24px; border-radius: 12px; min-width: 400px; }
.modal-content input, .modal-content select { display: block; width: 100%; margin-bottom: 12px; padding: 8px; border: 1px solid #ddd; border-radius: 6px; }
</style>