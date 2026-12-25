/**
 * ph_painted_view.js -- v1716
 *
 * A frontend-only node that paints its own body (Group Switch, Align) stands
 * EMPTY under the Vue renderer ("Nodes 2.0"), which never calls
 * onDrawForeground. Here such a node gets its view (uls_vue_views.js, the one
 * switch point): a canvas in the node's body, painted by the node's OWN
 * onDrawForeground, with the clicks and the tooltips going to its OWN
 * onMouseDown / onMouseMove. One drawing for both renderers: nothing to keep
 * in step.
 *
 * What the painter reads: node._phViewW, the width to paint for (null under
 * the classic renderer, where node.size[0] counts). What it must not do while
 * that is set: change node.size -- the node's height is the frontend's there.
 */
import { registerVueView, refreshVueView } from "./uls_vue_views.js";

const SHARP = 2;            // the canvas holds this many pixels per unit: readable when zoomed in

// Pure: where a pointer on the canvas stands in the painter's units (the canvas is shown scaled by the zoom).
export function toUnits(clientX, clientY, rect, w, h) {
    return [(clientX - rect.left) * w / Math.max(rect.width, 1e-6), (clientY - rect.top) * h / Math.max(rect.height, 1e-6)];
}

export function paint(node, canvas, w, h) {
    const pw = Math.max(1, Math.round(w * SHARP)), ph = Math.max(1, Math.round(h * SHARP));
    if (canvas.width !== pw) canvas.width = pw;
    if (canvas.height !== ph) canvas.height = ph;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(SHARP, 0, 0, SHARP, 0, 0);
    ctx.clearRect(0, 0, w, h);
    node._phViewW = w;
    try { node.onDrawForeground(ctx); } finally { node._phViewW = null; }
}

// type: the node's type; heightOf(node): how high its painting is; signature(node): changes when it must be painted anew.
export function registerPaintedView(type, widgetName, heightOf, signature) {
    const widthOf = (node) => Math.max(200, Math.round(node._phViewRoot && node._phViewRoot.clientWidth || node.size[0]));
    registerVueView(type, {
        widgetName,
        label: type,
        signature: (node) => widthOf(node) + "|" + signature(node),
        render(node, root) {
            node._phViewRoot = root;
            let c = root.querySelector("canvas");
            if (!c) {
                c = document.createElement("canvas");
                c.style.cssText = "display:block;width:100%;cursor:pointer;";
                const at = (e) => toUnits(e.clientX, e.clientY, c.getBoundingClientRect(), c._phW, c._phH);
                c.addEventListener("pointerdown", (e) => {
                    if (e.button !== 0) return;
                    if (node.onMouseDown(e, at(e))) { e.stopPropagation(); e.preventDefault(); refreshVueView(node); }
                });
                c.addEventListener("pointermove", (e) => { if (node.hintAt) c.title = node.hintAt(at(e)); });
                root.replaceChildren(c);
            }
            const w = widthOf(node), h = heightOf(node);
            c._phW = w; c._phH = h;
            c.style.height = h + "px";
            root.style.height = root.style.minHeight = h + "px";
            paint(node, c, w, h);
        },
    });
}
