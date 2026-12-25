// Polyhedron FX -- the preview worker (v1234; v1235 screen + film). The pane posts {id, kind, rgb, H, W, st, pal, frame, tile,
// tileK}; the worker renders with the same ph_fx_core.js the pane used inline before and posts back
// {id, px, ms}. One module, one truth: nothing is computed differently here.
import * as C from "./ph_fx_core.js";

self.onmessage = (ev) => {
    const m = ev.data;
    const t0 = performance.now();
    try {
        let px;
        if (m.kind === "temporal") px = C.temporalRender(m.rgb, m.H, m.W, m.st, m.frame);
        else if (m.kind === "look") px = C.lookRender(m.rgb, m.H, m.W, m.st, m.frame);
        else if (m.kind === "glitch") px = C.glitchRender(m.rgb, m.H, m.W, m.st, m.frame);
        else if (m.kind === "screen") px = C.screenRender(m.rgb, m.H, m.W, m.st, m.frame);
        else if (m.kind === "film") px = C.filmRender(m.rgb, m.H, m.W, m.st, m.frame);
        else px = C.render(m.rgb, m.H, m.W, m.st, m.pal, m.frame, m.tile ? Float64Array.from(m.tile) : null, m.tileK | 0);
        self.postMessage({ id: m.id, px, ms: Math.round(performance.now() - t0) }, [px.buffer]);
    } catch (e) {
        self.postMessage({ id: m.id, error: String(e) });
    }
};
