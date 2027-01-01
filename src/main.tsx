import React from 'react';
import ReactDOM from 'react-dom/client';
import App from './App';
import { initBloodCore } from './core/bloodCoreBridge';
import './index.css';

// 启动阶段即预热 Blood Wasm 核心测速引擎（28.5 KB freestanding wasm）
void initBloodCore();

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);

if (import.meta.env.PROD && 'serviceWorker' in navigator) {
  const hadController = navigator.serviceWorker.controller !== null;
  let refreshing = false;
  navigator.serviceWorker.addEventListener('controllerchange', () => {
    if (!hadController || refreshing) return;
    refreshing = true;
    window.location.reload();
  });

  window.addEventListener('load', () => {
    navigator.serviceWorker
      .register('./sw.js', { scope: './', updateViaCache: 'none' })
      .then((reg) => {
        reg.update().catch(() => {});
      })
      .catch((err) => {
        console.warn('[PWA] Service Worker 註冊失敗:', err);
      });
  });
}
