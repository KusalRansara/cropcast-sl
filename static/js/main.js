/**
 * main.js — CropCast Sri Lanka
 * Global utility functions shared across all pages.
 */

'use strict';

// ── Number formatter ──────────────────────────────────────────
/**
 * Format a number with commas and 1 decimal place.
 * Returns '—' for null/undefined/NaN.
 */
function fmtNum(val) {
  if (val === null || val === undefined || isNaN(val)) return '—';
  const n = parseFloat(val);
  if (Math.abs(n) >= 1e6) return (n / 1e6).toFixed(2) + 'M';
  if (Math.abs(n) >= 1e3) return n.toLocaleString('en-US', { maximumFractionDigits: 1 });
  return n.toLocaleString('en-US', { maximumFractionDigits: 2 });
}

// ── Chart.js global defaults ──────────────────────────────────
if (typeof Chart !== 'undefined') {
  Chart.defaults.font.family = "'Inter', sans-serif";
  Chart.defaults.font.size   = 12;
  Chart.defaults.color       = '#6c757d';
  Chart.defaults.plugins.tooltip.backgroundColor = 'rgba(26,26,46,0.9)';
  Chart.defaults.plugins.tooltip.padding = 10;
  Chart.defaults.plugins.tooltip.cornerRadius = 6;
  Chart.defaults.plugins.tooltip.titleFont = { weight: '600', size: 12 };
  Chart.defaults.plugins.legend.labels.usePointStyle = true;
  Chart.defaults.plugins.legend.labels.padding = 16;
  Chart.defaults.animation.duration = 400;
}

// ── Active nav link ────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  const path = location.pathname;
  const map = {
    '/':           'nav-home',
    '/predict':    'nav-predict',
    '/explore':    'nav-explore',
    '/trends':     'nav-trends',
    '/model-info': 'nav-model-info',
    '/compare':    'nav-compare',
    '/map':        'nav-map',
    '/about':      'nav-about',
  };
  for (const [route, id] of Object.entries(map)) {
    if (route === '/' ? path === '/' : path.startsWith(route)) {
      const el = document.getElementById(id);
      if (el) el.classList.add('active');
    }
  }
});

// ── Dark mode ──────────────────────────────────────────────────
(function() {
  const saved = localStorage.getItem('theme') || 'light';
  document.documentElement.setAttribute('data-theme', saved);
})();

document.addEventListener('DOMContentLoaded', () => {
  const btn  = document.getElementById('dark-toggle');
  const icon = document.getElementById('dark-icon');
  function updateIcon() {
    const dark = document.documentElement.getAttribute('data-theme') === 'dark';
    if (icon) icon.className = dark ? 'bi bi-sun-fill' : 'bi bi-moon-fill';
  }
  updateIcon();
  if (btn) btn.addEventListener('click', () => {
    const dark = document.documentElement.getAttribute('data-theme') === 'dark';
    const next = dark ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    localStorage.setItem('theme', next);
    updateIcon();
  });
});

// v4 — professional redesign

// Navbar scroll shadow
document.addEventListener('DOMContentLoaded', () => {
  const nav = document.querySelector('.navbar');
  if (nav) {
    window.addEventListener('scroll', () => {
      nav.classList.toggle('scrolled', window.scrollY > 20);
    }, { passive: true });
  }
});

// (Language toggle removed)

// ── Smooth scroll for hash links ──────────────────────────────
document.addEventListener('click', e => {
  const a = e.target.closest('a[href^="#"]');
  if (!a) return;
  const target = document.querySelector(a.getAttribute('href'));
  if (target) { e.preventDefault(); target.scrollIntoView({ behavior: 'smooth', block: 'start' }); }
});
