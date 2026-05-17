import { createRouter, createWebHistory, type RouteRecordRaw } from 'vue-router'

const routes: RouteRecordRaw[] = [
  { path: '/', name: 'Dashboard', component: () => import('../views/Dashboard.vue'), meta: { title: '概览看板' } },
  { path: '/products', name: 'Products', component: () => import('../views/Products.vue'), meta: { title: '商品管理' } },
  { path: '/products/:id', name: 'ProductDetail', component: () => import('../views/ProductDetail.vue'), meta: { title: '商品详情' } },
  { path: '/prices', name: 'PriceRecords', component: () => import('../views/PriceRecords.vue'), meta: { title: '价格录入' } },
  { path: '/training', name: 'Training', component: () => import('../views/Training.vue'), meta: { title: '模型训练' } },
  { path: '/predict', name: 'Predict', component: () => import('../views/Predict.vue'), meta: { title: '预测中心' } },
  { path: '/analysis', name: 'Analysis', component: () => import('../views/Analysis.vue'), meta: { title: '结果分析' } },
  { path: '/suppliers', name: 'Suppliers', component: () => import('../views/Suppliers.vue'), meta: { title: '供应商管理' } },
]

const router = createRouter({
  history: createWebHistory(),
  routes,
})

export default router