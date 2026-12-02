import { app } from '../../scripts/app.js';

// Preset Unpack 前端：
// 后端 execute 把「本次每个输出口装的是哪个类」通过 ui.psl_preset 回传，
// 这里把它贴到 6 个输出口的标签上（"1 · Tensor"、"4 · 空"）。
//
// 为什么需要它：6 个输出口都是 * 类型，颜色一样、名字一样，接错顺序前端不会拦
// （comfy_execution/validation.py 对 * 双向放行），只会在下游节点内部报错。
// 切换预设序号后重跑一次，标签就是核对 6 条线顺序的最快方式。
//
// 标签只写 output slot 的 label（NodeSlot.renderingLabel = label || localized_name
// || name）：不进 prompt、不参与缓存签名；会随工作流文件保存（NodeSlot.toJSON
// 带 label），所以下次打开工作流还能看到上次运行的类名，重跑后自动刷新。

const NODE_ID = 'PSLPresetUnpack';
const EMPTY_LABEL = '空';

app.registerExtension({
    name: 'Comfy.PersonalUtilities.PresetUnpack',

    async nodeCreated(node) {
        if (node.comfyClass !== NODE_ID) return;

        const prevOnExecuted = node.onExecuted;
        node.onExecuted = function (output) {
            const result = prevOnExecuted?.apply(this, arguments);
            try {
                applySlotLabels(this, output);
            } catch (error) {
                // 标签只是辅助显示：出问题也不能影响节点本身，记录后继续
                console.warn('[PresetUnpack] 刷新输出口标签失败', error);
            }
            return result;
        };
    },
});

function applySlotLabels(node, output) {
    const payload = Array.isArray(output?.psl_preset) ? output.psl_preset[0] : null;
    const slotTypes = payload?.slots;
    if (!Array.isArray(slotTypes)) return;

    let changed = false;
    slotTypes.forEach((typeName, i) => {
        const slot = node.outputs?.[i];
        if (!slot) return;
        const label = `${i + 1} · ${typeName ?? EMPTY_LABEL}`;
        if (slot.label === label) return;
        slot.label = label;
        changed = true;
    });

    // 槽位是 shallowReactive 的，Vue 节点渲染器会自己更新；画布渲染器要手动标脏。
    if (changed) node.graph?.setDirtyCanvas?.(true, true);
}
