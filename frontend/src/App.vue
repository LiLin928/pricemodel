<template>
  <div class="app-container">
    <AppNav />
    <main class="main-content">
      <router-view />
    </main>
  </div>
</template>

<script setup lang="ts">
import AppNav from './components/AppNav.vue'
</script>

<style>
* { margin: 0; padding: 0; box-sizing: border-box; }
body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #f5f7fa; color: #333; }
.app-container { display: flex; min-height: 100vh; }
.main-content { flex: 1; padding: 24px; margin-left: 220px; }
@media (max-width: 768px) { .main-content { margin-left: 0; padding: 16px; } }
</style>