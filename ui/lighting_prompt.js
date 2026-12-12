import { app } from '../../scripts/app.js';

// ============================================================
//  Lighting Prompt Builder — 光影提示词构建器
//
//  面板读 ui/lighting_catalog.json（与后端同一份词表），渲染带预览图的分区图库；
//  选择写进隐藏的 lighting_state widget（随工作流保存），实时预览走后端
//  /psl/lighting/preview 路由 —— 拼词逻辑只有 Python 一份实现，面板与节点输出永远一致。
//
//  用户自定义的一键风格存在 node.properties.psl_lighting_styles：随工作流保存、
//  不进 prompt，所以不会因为多存了几条风格就让节点缓存失效。
// ============================================================

const NODE_ID = 'PSLLightingPrompt';
const STATE_WIDGET = 'lighting_state';
const STYLE_PROP = 'psl_lighting_styles';
const UI_PROP = 'psl_lighting_ui';
const ASSET_BASE = new URL('assets/lighting/', import.meta.url).href;
const CATALOG_URL = new URL('lighting_catalog.json', import.meta.url).href;
const PREVIEW_URL = '/psl/lighting/preview';
const WEIGHT_MIN = 0.5;
const WEIGHT_MAX = 1.5;
const WEIGHT_STEP = 0.1;
const LANGS = [
    { id: 'en', label: '英文' },
    { id: 'zh', label: '中文' },
    { id: 'both', label: '双语' },
];
const KIND_LABEL = { named: '命名光型', recipe: '常用组合', user: '我的风格' };
const BLANK = 'data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7';

let catalogPromise = null;
function loadCatalog() {
    if (!catalogPromise) {
        catalogPromise = fetch(CATALOG_URL).then((res) => {
            if (!res.ok) throw new Error('词表加载失败 HTTP ' + res.status);
            return res.json();
        });
    }
    return catalogPromise;
}

let stylesInjected = false;
function injectStyles() {
    if (stylesInjected || document.getElementById('lp-styles')) return;
    stylesInjected = true;
    const s = document.createElement('style');
    s.id = 'lp-styles';
    s.textContent = `
        .lp-root {
            display: flex; flex-direction: column; width: 100%; height: 100%;
            background: #1f1f1f; border-radius: 6px; margin-top: 5px; box-sizing: border-box;
            font-size: 12px; color: #ddd; overflow: hidden; user-select: none;
        }
        .lp-top {
            display: flex; align-items: center; gap: 6px; row-gap: 4px; flex-wrap: wrap;
            padding: 6px 8px; background: #2a2a2a; border-bottom: 1px solid #444; flex: 0 0 auto;
        }
        .lp-btn {
            background: #3d3d3d; color: #eee; border: 1px solid #555; border-radius: 4px;
            padding: 3px 8px; font-size: 12px; cursor: pointer; white-space: nowrap;
        }
        .lp-btn:hover { border-color: #0095ff; }
        .lp-btn.primary { background: rgba(47, 121, 191, 0.85); border-color: rgba(47, 121, 191, 0.9); color: #fff; }
        .lp-spacer { flex: 1 1 auto; }
        .lp-seg { display: inline-flex; border: 1px solid #555; border-radius: 4px; overflow: hidden; }
        .lp-seg button {
            background: #2f2f2f; color: #bbb; border: 0; padding: 3px 8px; font-size: 12px; cursor: pointer;
        }
        .lp-seg button.active { background: #0095ff; color: #fff; }
        .lp-active { color: #9cd; font-size: 11px; max-width: 100%; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
        .lp-styles { flex: 0 0 auto; border-bottom: 1px solid #333; background: #242424; }
        .lp-styles-head { display: flex; align-items: center; gap: 6px; padding: 5px 8px; }
        .lp-styles-body { max-height: 190px; overflow-y: auto; padding: 0 8px 6px; }
        .lp-group-title { color: #8a8a8a; font-size: 11px; margin: 4px 0 3px; }
        .lp-style-grid {
            display: grid; grid-template-columns: repeat(auto-fill, minmax(92px, 1fr)); gap: 5px;
            grid-auto-rows: max-content;
        }
        .lp-card {
            position: relative; cursor: pointer; border: 2px solid transparent; border-radius: 6px;
            background: #161616; overflow: hidden; box-sizing: border-box; min-width: 0;
        }
        .lp-card:hover { border-color: #556; }
        .lp-card.selected { border-color: #0095ff; }
        .lp-card.dropped { opacity: 0.42; }
        .lp-card img { width: 100%; aspect-ratio: 1 / 1; display: block; object-fit: cover; background: #0d0d0d; }
        .lp-card .lp-name {
            font-size: 11px; padding: 2px 3px 3px; text-align: center; white-space: nowrap;
            overflow: hidden; text-overflow: ellipsis; color: #ccc;
        }
        .lp-card .lp-badge {
            position: absolute; top: 3px; right: 3px; background: #0095ff; color: #fff;
            border-radius: 9px; font-size: 10px; line-height: 15px; padding: 0 5px;
        }
        .lp-card .lp-del {
            position: absolute; top: 3px; left: 3px; width: 16px; height: 16px; line-height: 15px;
            text-align: center; border-radius: 8px; background: rgba(0, 0, 0, 0.65); color: #f88;
            font-size: 12px; cursor: pointer;
        }
        .lp-card .lp-del:hover { background: #a33; color: #fff; }
        .lp-tabs { display: flex; gap: 2px; padding: 4px 6px 0; background: #232323; overflow-x: auto; flex: 0 0 auto; }
        .lp-tab {
            padding: 4px 8px; border-radius: 4px 4px 0 0; cursor: pointer; white-space: nowrap;
            color: #aaa; background: #2c2c2c; flex: 0 0 auto;
        }
        .lp-tab:hover { color: #fff; }
        .lp-tab.active { background: #1f1f1f; color: #fff; box-shadow: inset 0 -2px 0 #0095ff; }
        .lp-tab .lp-count { color: #0095ff; margin-left: 3px; }
        .lp-grid {
            flex: 1 1 auto; min-height: 90px; overflow-y: auto; padding: 8px;
            display: grid; grid-template-columns: repeat(auto-fill, minmax(86px, 1fr)); gap: 6px;
            align-content: start; grid-auto-rows: max-content;
        }
        .lp-empty { color: #777; padding: 18px 8px; text-align: center; grid-column: 1 / -1; }
        .lp-chips {
            flex: 0 0 auto; max-height: 84px; overflow-y: auto; display: flex; flex-wrap: wrap;
            gap: 4px; padding: 6px 8px; border-top: 1px solid #333; background: #232323;
        }
        .lp-chip {
            display: inline-flex; align-items: center; gap: 3px; background: #191919;
            border: 1px solid #3a3a3a; border-radius: 12px; padding: 1px 5px 1px 7px; font-size: 11px;
        }
        .lp-chip.dropped { opacity: 0.5; text-decoration: line-through; }
        .lp-chip button {
            background: transparent; border: 0; color: #9ab; cursor: pointer; font-size: 12px;
            padding: 0 3px; line-height: 14px;
        }
        .lp-chip button:hover { color: #fff; }
        .lp-chip .lp-w { color: #9cd; min-width: 26px; text-align: center; }
        .lp-chip .lp-layer { color: #777; }
        .lp-foot { flex: 0 0 auto; padding: 0 8px 8px; display: flex; flex-direction: column; gap: 4px; }
        .lp-warn { color: #e8b860; font-size: 11px; }
        .lp-prompt {
            width: 100%; height: 58px; box-sizing: border-box; resize: none; background: #141414;
            border: 1px solid #333; border-radius: 4px; color: #c8c8c8; font-size: 11px;
            font-family: inherit; padding: 4px 6px; user-select: text;
        }
        .lp-io { padding: 4px 8px 8px; display: flex; flex-direction: column; gap: 4px; }
        .lp-io textarea {
            width: 100%; height: 70px; box-sizing: border-box; background: #141414; color: #ccc;
            border: 1px solid #444; border-radius: 4px; font-size: 11px; font-family: monospace;
            padding: 4px; user-select: text;
        }
        .lp-io input {
            background: #141414; color: #eee; border: 1px solid #444; border-radius: 4px;
            padding: 3px 6px; font-size: 12px; user-select: text;
        }
        .lp-row { display: flex; gap: 6px; align-items: center; }
        .lp-float {
            position: fixed; z-index: 100000; width: 300px; background: #1b1b1b; color: #ddd;
            border: 1px solid #444; border-radius: 8px; padding: 8px; pointer-events: none;
            box-shadow: 0 10px 28px rgba(0, 0, 0, 0.55); font-size: 12px; box-sizing: border-box;
        }
        .lp-float img { width: 100%; border-radius: 6px; display: block; background: #0d0d0d; }
        .lp-float-title { margin-top: 6px; font-weight: 600; color: #fff; }
        .lp-float-note { color: #9a9a9a; margin-top: 2px; }
        .lp-float-prompt { color: #8fc; margin-top: 4px; word-break: break-word; }
        .lp-float-close {
            position: absolute; top: 6px; right: 6px; width: 22px; height: 22px; line-height: 20px;
            text-align: center; border-radius: 11px; background: rgba(0, 0, 0, 0.72); color: #ddd;
            border: 1px solid #666; font-size: 14px; cursor: pointer; pointer-events: auto; z-index: 1;
        }
        .lp-float-close:hover { background: #a33; color: #fff; border-color: #a33; }
        .lp-btn.off { color: #999; border-color: #444; }
    `;
    document.head.appendChild(s);
}

function thumbUrl(entry) {
    return ASSET_BASE + entry.thumb;
}

function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
}

function sameItems(a, b) {
    if (a.length !== b.length) return false;
    const left = a.map((x) => x.id).sort();
    const right = b.map((x) => x.id).sort();
    return left.every((id, index) => id === right[index]);
}

function createPanel(node, stateW) {
    const state = {
        catalog: null,
        itemsById: new Map(),
        lang: 'en',
        sel: [],
        styles: [],
        activeStyle: null,
        tab: 'position',
        dropped: new Set(),
        warnings: [],
        prompt: '',
        error: '',
        stylesOpen: false,
        ioMode: null,
        hoverPreview: true,
    };
    let previewTimer = null;
    let previewSeq = 0;
    let floatEl = null;
    let hideTimer = null;
    let stylesBodyEl = null;

    const root = el('div', 'lp-root');
    const top = el('div', 'lp-top');
    const stylesBox = el('div', 'lp-styles');
    const tabs = el('div', 'lp-tabs');
    const grid = el('div', 'lp-grid');
    const chips = el('div', 'lp-chips');
    const foot = el('div', 'lp-foot');
    const warn = el('div', 'lp-warn');
    const promptBox = el('textarea', 'lp-prompt');
    promptBox.readOnly = true;
    promptBox.spellcheck = false;
    foot.append(warn, promptBox);
    root.append(top, stylesBox, tabs, grid, chips, foot);

    function serialize() {
        return { v: 1, lang: state.lang, styles: state.styles, sel: state.sel };
    }

    function notifyWorkflowChanged() {
        try {
            app.extensionManager?.workflow?.activeWorkflow?.changeTracker?.captureCanvasState?.();
        } catch (error) {
            console.warn('[LightingPrompt] 标记工作流变更失败', error);
        }
    }

    function syncWidget() {
        if (!stateW) return;
        stateW.value = JSON.stringify(serialize());
        notifyWorkflowChanged();
    }

    function clampWeight(value) {
        const num = Number(value);
        if (!Number.isFinite(num)) return 1;
        return Math.min(WEIGHT_MAX, Math.max(WEIGHT_MIN, Math.round(num * 100) / 100));
    }

    function restore() {
        state.hoverPreview = loadUi().hoverPreview !== false;
        if (!state.catalog) return;
        let data = null;
        try {
            data = JSON.parse(stateW?.value || '{}');
        } catch (error) {
            data = null;
        }
        if (!data || typeof data !== 'object') data = {};
        state.lang = LANGS.some((l) => l.id === data.lang) ? data.lang : 'en';
        state.sel = (Array.isArray(data.sel) ? data.sel : [])
            .filter((entry) => entry && state.itemsById.has(entry.id))
            .map((entry) => ({ id: entry.id, w: clampWeight(entry.w) }));
        state.styles = (Array.isArray(data.styles) ? data.styles : [])
            .filter((entry) => entry && typeof entry === 'object')
            .map((entry) => ({
                id: String(entry.id || ''),
                zh: String(entry.zh || ''),
                pe: String(entry.pe || ''),
                pz: String(entry.pz || ''),
                user: Boolean(entry.user),
            }));
        state.activeStyle = state.styles.length ? state.styles[0].id : null;
        renderAll();
        requestPreview();
    }

    function userStyles() {
        const list = node.properties?.[STYLE_PROP];
        return Array.isArray(list) ? list.filter((s) => s && typeof s === 'object' && Array.isArray(s.items)) : [];
    }

    function allStyles() {
        if (!state.catalog) return [];
        const builtin = state.catalog.styles.map((s) => ({ ...s, user: false }));
        return builtin.concat(userStyles().map((s) => ({ ...s, kind: 'user', user: true })));
    }

    function findStyle(id) {
        return allStyles().find((s) => s.id === id) || null;
    }

    // 词表里的内置风格 items 是纯 id 字符串，自定义风格存的是 {id, w}；两种都归一成后者
    function styleEntries(style) {
        return (style.items || [])
            .map((entry) => (typeof entry === 'string'
                ? { id: entry, w: 1 }
                : { id: entry && entry.id, w: clampWeight(entry && entry.w !== undefined ? entry.w : 1) }))
            .filter((entry) => state.itemsById.has(entry.id));
    }

    function applyStyle(id) {
        const style = findStyle(id);
        if (!style) return;
        if (state.activeStyle === id) {
            state.sel = [];
            state.styles = [];
            state.activeStyle = null;
        } else {
            state.sel = styleEntries(style);
            state.styles = [{
                id: style.id,
                zh: style.zh,
                pe: style.pe || '',
                pz: style.pz || '',
                user: Boolean(style.user),
            }];
            state.activeStyle = style.id;
        }
        syncWidget();
        renderAll();
        requestPreview();
    }

    function styleDirty() {
        const style = state.activeStyle ? findStyle(state.activeStyle) : null;
        if (!style) return false;
        return !sameItems(state.sel, styleEntries(style));
    }

    function renderTop() {
        top.textContent = '';
        const toggle = el('button', 'lp-btn', state.stylesOpen ? '一键风格 ▴' : '一键风格 ▾');
        toggle.dataset.action = 'toggle-styles';
        top.append(toggle);

        const active = el('span', 'lp-active');
        const style = state.activeStyle ? findStyle(state.activeStyle) : null;
        active.textContent = style
            ? '当前：' + style.zh + (styleDirty() ? '（已修改）' : '')
            : '未套用风格';
        top.append(active);
        top.append(el('span', 'lp-spacer'));

        const hover = el('button', 'lp-btn' + (state.hoverPreview ? '' : ' off'), state.hoverPreview ? '悬浮预览：开' : '悬浮预览：关');
        hover.dataset.action = 'toggle-hover';
        hover.title = '鼠标悬停时是否弹出大图预览';
        top.append(hover);

        const seg = el('div', 'lp-seg');
        for (const lang of LANGS) {
            const b = el('button', state.lang === lang.id ? 'active' : '', lang.label);
            b.dataset.action = 'lang';
            b.dataset.id = lang.id;
            seg.append(b);
        }
        top.append(seg);
    }

    function renderStyles() {
        stylesBox.textContent = '';
        stylesBodyEl = null;
        const head = el('div', 'lp-styles-head');
        head.append(el('span', 'lp-active', state.stylesOpen ? '点缩略图套用，再点一次取消；套用后仍可手动增删' : ''));
        head.append(el('span', 'lp-spacer'));
        const save = el('button', 'lp-btn', '存为风格');
        save.dataset.action = 'io-save';
        const io = el('button', 'lp-btn', '导入/导出');
        io.dataset.action = 'io-toggle';
        const clear = el('button', 'lp-btn', '清空');
        clear.dataset.action = 'clear';
        head.append(save, io, clear);
        stylesBox.append(head);

        if (state.ioMode) {
            const box = el('div', 'lp-io');
            const row = el('div', 'lp-row');
            if (state.ioMode === 'save') {
                const input = el('input');
                input.placeholder = '风格名称';
                input.dataset.role = 'style-name';
                input.style.flex = '1 1 auto';
                row.append(input);
                const ok = el('button', 'lp-btn primary', '保存');
                ok.dataset.action = 'io-save-ok';
                const cancel = el('button', 'lp-btn', '取消');
                cancel.dataset.action = 'io-close';
                row.append(ok, cancel);
                box.append(row);
            } else {
                const area = el('textarea');
                area.dataset.role = 'io-text';
                area.placeholder = state.ioMode === 'import' ? '粘贴导出的 JSON' : '';
                area.readOnly = state.ioMode === 'export';
                area.value = state.ioMode === 'export' ? JSON.stringify(userStyles(), null, 2) : '';
                box.append(area);
                const ok = el('button', 'lp-btn primary', state.ioMode === 'import' ? '导入' : '复制');
                ok.dataset.action = state.ioMode === 'import' ? 'io-import-ok' : 'io-copy';
                const cancel = el('button', 'lp-btn', '关闭');
                cancel.dataset.action = 'io-close';
                row.append(ok, cancel);
                box.append(row);
            }
            stylesBox.append(box);
        }

        if (!state.stylesOpen) return;
        const body = el('div', 'lp-styles-body');
        for (const kind of ['named', 'recipe', 'user']) {
            const list = allStyles().filter((s) => (s.kind || 'named') === kind);
            if (!list.length) continue;
            body.append(el('div', 'lp-group-title', KIND_LABEL[kind]));
            const wrap = el('div', 'lp-style-grid');
            for (const style of list) {
                const card = el('div', 'lp-card' + (state.activeStyle === style.id ? ' selected' : ''));
                card.dataset.action = 'style';
                card.dataset.id = style.id;
                const img = el('img');
                img.loading = 'lazy';
                img.src = thumbUrl(style);
                img.onerror = () => { img.src = BLANK; };
                card.append(img, el('div', 'lp-name', style.zh));
                if (style.user) {
                    const del = el('div', 'lp-del', '×');
                    del.dataset.action = 'style-del';
                    del.dataset.id = style.id;
                    del.title = '删除这个自定义风格';
                    card.append(del);
                }
                wrap.append(card);
            }
            body.append(wrap);
        }
        stylesBox.append(body);
        stylesBodyEl = body;
        fitStylesBody();
    }

    function renderTabs() {
        tabs.textContent = '';
        if (!state.catalog) return;
        for (const layer of state.catalog.layers) {
            const count = state.sel.filter((s) => state.itemsById.get(s.id)?.layer === layer.id).length;
            const tab = el('div', 'lp-tab' + (state.tab === layer.id ? ' active' : ''), layer.zh);
            tab.dataset.action = 'tab';
            tab.dataset.id = layer.id;
            tab.title = layer.desc || '';
            if (count) tab.append(el('span', 'lp-count', String(count)));
            tabs.append(tab);
        }
    }

    function renderGrid() {
        grid.textContent = '';
        if (!state.catalog) {
            grid.append(el('div', 'lp-empty', '词表加载中…'));
            return;
        }
        const selected = new Map(state.sel.map((s) => [s.id, s.w]));
        const items = state.catalog.items.filter((item) => item.layer === state.tab);
        for (const item of items) {
            const card = el('div', 'lp-card');
            card.dataset.action = 'item';
            card.dataset.id = item.id;
            if (selected.has(item.id)) card.classList.add('selected');
            if (state.dropped.has(item.id)) card.classList.add('dropped');
            const img = el('img');
            img.loading = 'lazy';
            img.src = thumbUrl(item);
            img.onerror = () => { img.src = BLANK; };
            card.append(img, el('div', 'lp-name', item.zh));
            if (selected.has(item.id)) {
                const weight = selected.get(item.id);
                card.append(el('div', 'lp-badge', weight === 1 ? '✓' : '×' + weight));
            }
            grid.append(card);
        }
    }

    function renderChips() {
        chips.textContent = '';
        if (!state.catalog) return;
        if (!state.sel.length) {
            chips.append(el('span', 'lp-active', '还没选任何条目'));
            return;
        }
        for (const entry of state.sel) {
            const item = state.itemsById.get(entry.id);
            if (!item) continue;
            const chip = el('div', 'lp-chip' + (state.dropped.has(entry.id) ? ' dropped' : ''));
            chip.title = state.dropped.has(entry.id) ? '与同组条目互斥，未进提示词' : item.note || '';
            chip.append(el('span', 'lp-layer', state.catalog.layers.find((l) => l.id === item.layer)?.zh || ''));
            chip.append(el('span', '', item.zh));
            const minus = el('button', '', '−');
            minus.dataset.action = 'weight';
            minus.dataset.id = entry.id;
            minus.dataset.step = String(-WEIGHT_STEP);
            const value = el('span', 'lp-w', entry.w === 1 ? '1.0' : entry.w.toFixed(1));
            const plus = el('button', '', '+');
            plus.dataset.action = 'weight';
            plus.dataset.id = entry.id;
            plus.dataset.step = String(WEIGHT_STEP);
            const remove = el('button', '', '×');
            remove.dataset.action = 'item';
            remove.dataset.id = entry.id;
            chip.append(minus, value, plus, remove);
            chips.append(chip);
        }
    }

    function renderPreview() {
        promptBox.value = state.error ? '预览失败：' + state.error : state.prompt;
        const lines = [];
        if (state.warnings.length) lines.push('⚠ ' + state.warnings.join('；'));
        if (state.dropped.size) {
            const names = state.sel
                .filter((s) => state.dropped.has(s.id))
                .map((s) => state.itemsById.get(s.id)?.zh)
                .filter(Boolean);
            if (names.length) lines.push('互斥未计入：' + names.join('、'));
        }
        warn.textContent = lines.join('　');
    }

    function renderAll() {
        renderTop();
        renderStyles();
        renderTabs();
        renderGrid();
        renderChips();
        renderPreview();
    }

    function requestPreview() {
        clearTimeout(previewTimer);
        previewTimer = setTimeout(async () => {
            const seq = ++previewSeq;
            try {
                const res = await fetch(PREVIEW_URL, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ state: serialize() }),
                });
                const data = await res.json();
                if (seq !== previewSeq) return;
                if (data.error) {
                    state.error = data.error;
                } else {
                    state.error = '';
                    state.prompt = data.prompt || '';
                    state.dropped = new Set((data.dropped || []).map((d) => d.id));
                    state.warnings = data.warnings || [];
                }
            } catch (error) {
                if (seq !== previewSeq) return;
                state.error = String(error);
            }
            renderPreview();
            renderChips();
            for (const card of grid.querySelectorAll('.lp-card')) {
                card.classList.toggle('dropped', state.dropped.has(card.dataset.id));
            }
        }, 90);
    }

    function loadUi() {
        const ui = node.properties?.[UI_PROP];
        return ui && typeof ui === 'object' ? ui : {};
    }

    function persistUi() {
        node.properties = node.properties || {};
        node.properties[UI_PROP] = { ...loadUi(), hoverPreview: state.hoverPreview };
        notifyWorkflowChanged();
    }

    // 预设栏高度：按卡片实际高度留出「分组标题 + 完整 3 行」
    function fitStylesBody() {
        const body = stylesBodyEl;
        if (!body || !body.isConnected) return;
        const card = body.querySelector('.lp-card');
        if (!card) return;
        const title = body.querySelector('.lp-group-title');
        const need = (title ? title.offsetHeight + 7 : 0) + 3 * card.offsetHeight + 10 + 8;
        const cap = Math.max(190, root.clientHeight * 0.6);
        body.style.maxHeight = Math.min(need, cap) + 'px';
    }

    function hideFloat() {
        clearTimeout(hideTimer);
        if (floatEl) floatEl.remove();
        floatEl = null;
    }

    function scheduleHide() {
        clearTimeout(hideTimer);
        hideTimer = setTimeout(hideFloat, 160);
    }

    function showFloat(entry, anchor) {
        hideFloat();
        floatEl = el('div', 'lp-float');
        const img = el('img');
        img.src = thumbUrl(entry);
        img.onerror = () => { img.style.display = 'none'; };
        floatEl.append(img);
        floatEl.append(el('div', 'lp-float-title', entry.zh + ' · ' + entry.en));
        if (entry.note) floatEl.append(el('div', 'lp-float-note', entry.note));
        floatEl.append(el('div', 'lp-float-prompt', state.lang === 'zh' ? entry.pz : entry.pe));
        const close = el('div', 'lp-float-close', '×');
        close.title = '关闭悬浮预览（可在顶部「悬浮预览」重新打开）';
        close.addEventListener('click', (event) => {
            event.stopPropagation();
            state.hoverPreview = false;
            persistUi();
            hideFloat();
            renderTop();
        });
        floatEl.append(close);
        document.body.appendChild(floatEl);
        const rect = anchor.getBoundingClientRect();
        const width = 300;
        const height = floatEl.offsetHeight || 380;
        let left = rect.right + 10;
        if (left + width > window.innerWidth) left = Math.max(8, rect.left - width - 10);
        let topPx = rect.top + rect.height / 2 - height / 2;
        topPx = Math.max(8, Math.min(topPx, window.innerHeight - height - 8));
        floatEl.style.left = left + 'px';
        floatEl.style.top = topPx + 'px';
    }

    function entryFromCard(card) {
        if (!state.catalog || !card) return null;
        const id = card.dataset.id;
        if (card.dataset.action === 'style') return findStyle(id);
        return state.itemsById.get(id) || null;
    }

    function toggleItem(id) {
        const index = state.sel.findIndex((s) => s.id === id);
        if (index >= 0) {
            state.sel.splice(index, 1);
        } else {
            state.sel.push({ id, w: 1 });
        }
        syncWidget();
        renderTabs();
        renderGrid();
        renderChips();
        renderTop();
        requestPreview();
    }

    function changeWeight(id, step) {
        const entry = state.sel.find((s) => s.id === id);
        if (!entry) return;
        entry.w = clampWeight(Math.round((entry.w + step) * 10) / 10);
        syncWidget();
        renderGrid();
        renderChips();
        requestPreview();
    }

    function saveStyle(name) {
        const clean = (name || '').trim();
        if (!clean || !state.sel.length) return;
        const list = userStyles().slice();
        list.push({
            id: 'u_' + Date.now().toString(36),
            zh: clean,
            items: state.sel.map((s) => ({ id: s.id, w: s.w })),
            pe: '',
            pz: '',
        });
        node.properties = node.properties || {};
        node.properties[STYLE_PROP] = list;
        state.ioMode = null;
        state.stylesOpen = true;
        notifyWorkflowChanged();
        renderStyles();
    }

    function deleteStyle(id) {
        node.properties = node.properties || {};
        node.properties[STYLE_PROP] = userStyles().filter((s) => s.id !== id);
        if (state.activeStyle === id) {
            state.activeStyle = null;
            state.styles = [];
            syncWidget();
        }
        notifyWorkflowChanged();
        renderAll();
        requestPreview();
    }

    function importStyles(text) {
        let data = null;
        try {
            data = JSON.parse(text || '[]');
        } catch (error) {
            state.error = '导入失败：不是合法 JSON';
            renderPreview();
            return;
        }
        const incoming = (Array.isArray(data) ? data : []).filter(
            (s) => s && typeof s === 'object' && Array.isArray(s.items) && s.zh,
        );
        if (!incoming.length) {
            state.error = '导入失败：没有可用的风格条目';
            renderPreview();
            return;
        }
        const known = new Set(userStyles().map((s) => s.id));
        const merged = userStyles().slice();
        for (const style of incoming) {
            const id = known.has(style.id)
                ? 'u_' + Date.now().toString(36) + Math.random().toString(36).slice(2, 5)
                : style.id;
            known.add(id);
            merged.push({
                id,
                zh: String(style.zh),
                items: styleEntries(style),
                pe: String(style.pe || ''),
                pz: String(style.pz || ''),
            });
        }
        node.properties = node.properties || {};
        node.properties[STYLE_PROP] = merged;
        state.ioMode = null;
        state.error = '';
        notifyWorkflowChanged();
        renderStyles();
    }

    root.addEventListener('click', (event) => {
        const target = event.target.closest('[data-action]');
        if (!target) return;
        const action = target.dataset.action;
        const id = target.dataset.id;
        if (action === 'item') {
            toggleItem(id);
        } else if (action === 'weight') {
            changeWeight(id, Number(target.dataset.step));
        } else if (action === 'tab') {
            state.tab = id;
            hideFloat();
            renderTabs();
            renderGrid();
        } else if (action === 'style') {
            applyStyle(id);
        } else if (action === 'style-del') {
            event.stopPropagation();
            deleteStyle(id);
        } else if (action === 'toggle-styles') {
            state.stylesOpen = !state.stylesOpen;
            renderTop();
            renderStyles();
        } else if (action === 'lang') {
            state.lang = id;
            syncWidget();
            renderTop();
            requestPreview();
        } else if (action === 'toggle-hover') {
            state.hoverPreview = !state.hoverPreview;
            persistUi();
            if (!state.hoverPreview) hideFloat();
            renderTop();
        } else if (action === 'clear') {
            state.sel = [];
            state.styles = [];
            state.activeStyle = null;
            syncWidget();
            renderAll();
            requestPreview();
        } else if (action === 'io-save') {
            state.ioMode = state.ioMode === 'save' ? null : 'save';
            renderStyles();
        } else if (action === 'io-toggle') {
            state.ioMode = state.ioMode ? null : 'export';
            renderStyles();
        } else if (action === 'io-close') {
            state.ioMode = null;
            renderStyles();
        } else if (action === 'io-save-ok') {
            const input = stylesBox.querySelector('[data-role="style-name"]');
            saveStyle(input?.value);
        } else if (action === 'io-copy') {
            const area = stylesBox.querySelector('[data-role="io-text"]');
            if (area) {
                area.select();
                navigator.clipboard?.writeText(area.value).catch(() => {});
            }
        } else if (action === 'io-import-ok') {
            const area = stylesBox.querySelector('[data-role="io-text"]');
            importStyles(area?.value);
        }
    });

    root.addEventListener('mouseover', (event) => {
        if (!state.hoverPreview) return;
        const card = event.target.closest('.lp-card');
        if (!card) return;
        const entry = entryFromCard(card);
        if (entry) showFloat(entry, card);
    });
    root.addEventListener('mouseout', (event) => {
        const card = event.target.closest('.lp-card');
        if (card && !card.contains(event.relatedTarget)) scheduleHide();
    });
    grid.addEventListener('scroll', hideFloat);
    // 鼠标移到弹窗上时别让它消失，否则关闭按钮点不到
    document.addEventListener('mousemove', (event) => {
        if (!floatEl) return;
        const rect = floatEl.getBoundingClientRect();
        const inside = event.clientX >= rect.left && event.clientX <= rect.right
            && event.clientY >= rect.top && event.clientY <= rect.bottom;
        if (inside) clearTimeout(hideTimer);
        else if (!event.target.closest?.('.lp-card')) scheduleHide();
    });
    if (typeof ResizeObserver !== 'undefined') {
        new ResizeObserver(() => fitStylesBody()).observe(root);
    }

    return {
        root,
        restore,
        setCatalog(catalog) {
            state.catalog = catalog;
            state.itemsById = new Map(catalog.items.map((item) => [item.id, item]));
            restore();
        },
        fail(message) {
            grid.textContent = '';
            grid.append(el('div', 'lp-empty', '词表加载失败：' + message));
        },
    };
}

app.registerExtension({
    name: 'Comfy.PersonalUtilities.LightingPrompt',

    async nodeCreated(node) {
        if (node.comfyClass !== NODE_ID) return;
        injectStyles();

        const stateW = node.widgets?.find((w) => w.name === STATE_WIDGET);
        if (stateW) {
            stateW.hidden = true;
            stateW.computeSize = () => [0, -4];
        }
        if (node.size && (node.size[0] < 320 || node.size[1] < 320)) node.size = [430, 640];

        const panel = createPanel(node, stateW);
        node.addDOMWidget('lighting_panel', 'HTML', panel.root);

        loadCatalog()
            .then((catalog) => panel.setCatalog(catalog))
            .catch((error) => panel.fail(String(error)));

        node._pslLightingRestore = () => panel.restore();
        const prevOnConfigure = node.onConfigure;
        node.onConfigure = function (info) {
            const result = prevOnConfigure?.apply(this, arguments);
            setTimeout(() => panel.restore(), 0);
            return result;
        };
    },

    async loadedGraphNode(node) {
        if (node.comfyClass !== NODE_ID) return;
        node._pslLightingRestore?.();
    },
});
