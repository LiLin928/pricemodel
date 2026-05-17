<template>
  <div :ref="(el) => chartRef = el as HTMLElement | null" style="width:100%;height:400px"></div>
</template>

<script setup lang="ts">
import { ref, onMounted, watch } from 'vue'
import type { PriceTrendData } from '@/types'

const props = defineProps<{
  data: PriceTrendData[]
  title?: string
}>()

const chartRef = ref<HTMLElement | null>(null)

async function render() {
  if (!chartRef.value || !props.data.length) return
  const Plotly = await import('plotly.js-dist-min')
  const traces: Plotly.Data[] = [
    {
      x: props.data.map((d) => d.date),
      y: props.data.map((d) => d.purchase_price),
      type: 'scatter',
      mode: 'lines+markers',
      name: '进价',
      line: { color: '#ff6b6b' },
    },
  ]
  if (props.data[0]?.market_price) {
    traces.push({
      x: props.data.map((d) => d.date),
      y: props.data.map((d) => d.market_price),
      type: 'scatter',
      mode: 'lines+markers',
      name: '市场价',
      line: { color: '#4fc3f7', dash: 'dot' },
    })
  }
  const layout: Plotly.Layout = {
    title: props.title || '',
    height: 400,
    margin: { t: 40, b: 40, l: 60, r: 20 },
  }
  await Plotly.newPlot(chartRef.value, traces, layout, { responsive: true })
}

onMounted(render)
watch(() => props.data, render, { deep: true })
</script>