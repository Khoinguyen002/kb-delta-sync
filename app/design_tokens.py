"""Shared dark-charcoal & emerald-teal design tokens derived from the reference console UI."""

GOOGLE_FONTS_LINK = (
    '<link rel="preconnect" href="https://fonts.googleapis.com" />'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />'
    '<link href="https://fonts.googleapis.com/css2?family=Google+Sans+Flex:opsz,wght@6..144,400..700'
    '&family=Google+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet" />'
)

DESIGN_TOKENS_CSS = """
:root {
  /* Layer 1: Primitive Palette */
  --color-charcoal-950: #111317;
  --color-charcoal-900: #16191f;
  --color-charcoal-850: #1a1e25;
  --color-charcoal-800: #21262f;
  --color-charcoal-750: #272d38;
  --color-charcoal-700: #2d3440;
  --color-charcoal-600: #3a4352;

  --color-emerald-900: #0d4234;
  --color-emerald-600: #14a375;
  --color-emerald-500: #19b885;
  --color-emerald-400: #22d39b;

  --color-neutral-50: #f3f4f6;
  --color-neutral-200: #e5e7eb;
  --color-neutral-400: #9ca3af;
  --color-neutral-500: #6b7280;

  --color-amber-500: #f59e0b;
  --color-red-500: #ef4444;

  /* Layer 2: Semantic Tokens */
  --bg-canvas: var(--color-charcoal-950);
  --bg-header: var(--color-charcoal-900);
  --bg-surface: var(--color-charcoal-850);
  --bg-surface-elevated: var(--color-charcoal-800);
  --bg-surface-hover: var(--color-charcoal-750);
  --bg-banner: var(--color-emerald-900);

  --border-subtle: var(--color-charcoal-700);
  --border-strong: var(--color-charcoal-600);
  --border-focus: var(--color-emerald-500);

  --accent-primary: var(--color-emerald-500);
  --accent-primary-hover: var(--color-emerald-600);
  --accent-link: var(--color-emerald-400);
  --accent-soft: rgba(25, 184, 133, 0.12);

  --text-primary: var(--color-neutral-50);
  --text-body: var(--color-neutral-200);
  --text-secondary: var(--color-neutral-400);
  --text-muted: var(--color-neutral-500);
  --text-on-accent: #ffffff;

  --status-success: var(--color-emerald-500);
  --status-warn: var(--color-amber-500);
  --status-error: var(--color-red-500);

  /* Layer 3: Typography, Radii (Token Studio scale), Elevation */
  --font-sans: "Google Sans Flex Variable", "Google Sans Flex", "Google Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  --font-mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;

  --radius-sm: 10px;
  --radius-md: 14px;
  --radius-lg: 18px;
  --radius-xl: 22px;
  --radius-pill: 9999px;

  --shadow-panel: 0 22px 48px rgba(0, 0, 0, 0.44);
  --shadow-card: 0 6px 20px rgba(0, 0, 0, 0.24);
}

* {
  box-sizing: border-box;
  scrollbar-width: thin;
  scrollbar-color: var(--border-subtle) transparent;
}

::-webkit-scrollbar {
  width: 7px;
  height: 7px;
}

::-webkit-scrollbar-track {
  background: transparent;
}

::-webkit-scrollbar-thumb {
  background: var(--border-subtle);
  border-radius: 9999px;
}

body {
  margin: 0;
  background: var(--bg-canvas);
  color: var(--text-primary);
  font-family: var(--font-sans);
  font-size: 14px;
  line-height: 1.55;
  -webkit-font-smoothing: antialiased;
  font-feature-settings: "cv02", "cv03", "cv04", "cv11";
}

a {
  color: var(--accent-link);
  text-decoration: underline;
  text-underline-offset: 3px;
}

a:hover {
  color: var(--text-primary);
}

.topbar {
  background: var(--bg-header);
  border-bottom: 1px solid var(--border-subtle);
  padding: 0 24px;
  height: 58px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
}

.brand {
  display: flex;
  align-items: center;
  gap: 10px;
  font-weight: 600;
  font-size: 15px;
  color: var(--text-primary);
  letter-spacing: -0.015em;
}

.brand-mark {
  width: 30px;
  height: 30px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}

.nav-links {
  display: flex;
  align-items: center;
  gap: 22px;
}

.nav-link {
  color: var(--text-secondary);
  text-decoration: none;
  font-size: 13.5px;
  font-weight: 500;
  padding: 18px 2px;
  border-bottom: 2px solid transparent;
  transition: color 0.15s ease, border-color 0.15s ease;
}

.nav-link:hover {
  color: var(--text-primary);
}

.nav-link.active {
  color: var(--text-primary);
  border-bottom-color: var(--accent-primary);
}

.status-meta {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  font-size: 12.5px;
  font-weight: 500;
  color: var(--text-secondary);
}

.status-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--status-success);
  flex-shrink: 0;
}

.status-dot.warn {
  background: var(--status-warn);
}

.status-dot.error {
  background: var(--status-error);
}

.mono {
  font-family: var(--font-mono);
  font-size: 12.5px;
}
"""
