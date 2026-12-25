import DefaultTheme from 'vitepress/theme'
import type { Theme } from 'vitepress'
import 'virtual:mathjax-styles.css'
import './style.css'
import './docstrings.css'
import { setupVegaFigures } from './docsfits-figure' // copied by docs/make.jl

export default {
  extends: DefaultTheme,
  enhanceApp({ router }) {
    setupVegaFigures(router)
  },
} satisfies Theme
