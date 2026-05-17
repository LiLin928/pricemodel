/// <reference types="vite/client" />

declare module '*.vue' {
  import type { DefineComponent } from 'vue'
  const component: DefineComponent<object, object, unknown>
  export default component
}

// Plotly 类型声明
declare module 'plotly.js-dist-min' {
  export interface Data {
    x?: (string | number)[]
    y?: (string | number)[]
    type?: string
    mode?: string
    name?: string
    line?: { color?: string; dash?: string }
  }

  export interface Layout {
    title?: string
    height?: number
    margin?: { t?: number; b?: number; l?: number; r?: number }
  }

  export interface Config {
    responsive?: boolean
  }

  export function newPlot(
    root: HTMLElement,
    data: Data[],
    layout?: Layout,
    config?: Config
  ): Promise<void>

  export function update(
    root: HTMLElement,
    data: Data[],
    layout?: Layout
  ): Promise<void>

  export function purge(root: HTMLElement): void
}