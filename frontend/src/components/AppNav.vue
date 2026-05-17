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

<script setup lang="ts">
interface MenuItem {
  path: string
  label: string
  icon: string
}

const menuItems: MenuItem[] = [
  { path: '/', label: '概览看板', icon: '📊' },
  { path: '/products', label: '商品管理', icon: '📦' },
  { path: '/prices', label: '价格录入', icon: '💰' },
  { path: '/training', label: '模型训练', icon: '🧠' },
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