import { app } from "../../scripts/app.js";

const NODE_NAME = "GNMBlendShapeStudio";
const MORPH_NAMES = ["eyes_close", "wink_left", "wink_right", "mouth_open", "smile", "pucker", "snarl"];

function detectExtensionFolder() {
    try {
        if (import.meta.url) {
            const m = import.meta.url.match(/\/extensions\/([^\/]+)\//);
            if (m) return m[1];
        }
    } catch (e) {}
    return "ComfyUI-GNMHead";
}

app.registerExtension({
    name: "gnm.blendshape.studio",
    async beforeRegisterNodeDef(nodeType, nodeData, app) {
        if (nodeData.name !== NODE_NAME) return;
        const onNodeCreated = nodeType.prototype.onNodeCreated;
        const onExecuted = nodeType.prototype.onExecuted;
        const onWidgetChanged = nodeType.prototype.onWidgetChanged;

        nodeType.prototype.onNodeCreated = function () {
            const result = onNodeCreated?.apply(this, arguments);
            const folder = detectExtensionFolder();
            const container = document.createElement("div");
            container.style.cssText = "width:100%;height:100%;background:#1b1b1b;overflow:hidden;";
            const iframe = document.createElement("iframe");
            iframe.style.cssText = "width:100%;height:100%;border:none;display:block;";
            iframe.src = `/extensions/${folder}/gnm_blend_viewer.html`;
            container.appendChild(iframe);
            this._gnmContainer = container;
            this._gnmIframe = iframe;
            this._gnmReady = false;
            this._gnmUrl = null;
            this._gnmPendingUrl = null;

            this._gnmSendMorphs = () => {
                if (!this._gnmReady || !iframe.contentWindow) return;
                const weights = {};
                for (const name of MORPH_NAMES) {
                    const w = this.widgets?.find(w => w.name === name);
                    weights[name] = w ? Number(w.value) || 0 : 0;
                }
                iframe.contentWindow.postMessage({ type: "setMorphs", weights }, "*");
            };

            const onMessage = (ev) => {
                if (ev.source !== iframe.contentWindow) return;
                if (ev.data?.type === "ready") {
                    this._gnmReady = true;
                    const url = this._gnmUrl || this._gnmPendingUrl;
                    if (url) {
                        this._gnmPendingUrl = null;
                        iframe.contentWindow.postMessage({ type: "loadGLB", url }, "*");
                    }
                    this._gnmSendMorphs();
                }
            };
            const attachListener = () => {
                if (!this._gnmListenerAttached) {
                    window.addEventListener("message", onMessage);
                    this._gnmListenerAttached = true;
                }
            };
            const detachListener = () => {
                if (this._gnmListenerAttached) {
                    window.removeEventListener("message", onMessage);
                    this._gnmListenerAttached = false;
                }
            };
            attachListener();
            const origRemoved = this.onRemoved;
            this.onRemoved = function () {
                detachListener();
                return origRemoved?.apply(this, arguments);
            };
            const prevOnAdded = this.onAdded;
            this.onAdded = function () {
                const out = prevOnAdded?.apply(this, arguments);
                attachListener();
                if (!this._gnmPreviewWidget && this._gnmContainer) {
                    this._gnmPreviewWidget = this.addDOMWidget("gnm_blend_preview", "gnm_blend_preview", this._gnmContainer, { getMinHeight: () => 470 });
                }
                this._gnmSendMorphs?.();
                return out;
            };

            const node = this;
            setTimeout(() => {
                for (const name of MORPH_NAMES) {
                    const w = node.widgets?.find(w => w.name === name);
                    if (w && !w._gnmHooked) {
                        w._gnmHooked = true;
                        const orig = w.callback;
                        w.callback = function (v, ...args) {
                            const out = orig?.apply(this, [v, ...args]);
                            node._gnmSendMorphs?.();
                            return out;
                        };
                    }
                }
                node._gnmSendMorphs();
            }, 0);

            this.setSize([Math.max(560, this.size?.[0] || 560), 840]);
            return result;
        };

        nodeType.prototype.onWidgetChanged = function (name, value, oldValue, widget) {
            const out = onWidgetChanged?.apply(this, arguments);
            if (MORPH_NAMES.includes(name)) this._gnmSendMorphs?.();
            return out;
        };

        nodeType.prototype.onExecuted = function (message) {
            onExecuted?.apply(this, arguments);
            const item = message?.["3d"]?.[0];
            if (item && item.filename) {
                const sub = item.subfolder ? `&subfolder=${encodeURIComponent(item.subfolder)}` : "";
                const url = `/view?filename=${encodeURIComponent(item.filename)}${sub}&type=${encodeURIComponent(item.type || "output")}&t=${Date.now()}`;
                this._gnmUrl = url;
                if (this._gnmIframe?.contentWindow) {
                    if (this._gnmReady) this._gnmIframe.contentWindow.postMessage({ type: "loadGLB", url }, "*");
                    else this._gnmPendingUrl = url;
                }
            }
            this._gnmSendMorphs?.();
        };
    },
});
