#!/usr/bin/env python3
"""
Terrain / texture tiles for Pixelry.

- set_tiling(pipe): switch every Conv2d in the UNet+VAE to 'circular' padding so the
  generated texture wraps seamlessly left<->right and top<->bottom -> the pixelized result
  is a true tileable tile (repeat it in a grid with no visible seams).
- water_frames(): animate a water tile with travelling sine waves (per-row horizontal roll),
  wrapping so it stays seamlessly tileable AND loops in time. A different flow from creature
  rigging — it's surface displacement, not limbs.
- make_pond(): tile an (animated) tile into a grid to preview a pond/field.
"""
import numpy as np
from PIL import Image


def set_tiling(pipe, enable=True):
    """Patch Conv2d padding_mode on the UNet + VAE. Returns how many layers were changed."""
    import torch
    mode = "circular" if enable else "zeros"
    n = 0
    for attr in ("unet", "vae"):
        mod = getattr(pipe, attr, None)
        if mod is None:
            continue
        for layer in mod.modules():
            if isinstance(layer, torch.nn.Conv2d) and layer.padding_mode != mode:
                layer.padding_mode = mode
                n += 1
    return n


def water_frames(tile, frames=8, amp=2, periods=2):
    """Travelling-wave water animation. Each row shifts horizontally by a sine whose phase
    advances per frame -> ripples scroll. np.roll wraps, so every frame is still seamlessly
    tileable, and after `frames` the phase completes a loop. `periods` (integer) waves down
    the tile keeps it continuous across vertical tile seams."""
    arr = np.array(tile.convert("RGB"))
    H, W = arr.shape[:2]
    out = []
    for f in range(frames):
        ph = 2 * np.pi * f / frames
        sh = np.empty_like(arr)
        for y in range(H):
            dx = int(round(amp * np.sin(2 * np.pi * periods * y / H + ph)))
            sh[y] = np.roll(arr[y], dx, axis=0)
        out.append(Image.fromarray(sh, "RGB"))
    return out


WATER_STYLES = {
    "ocean":    [(14, 42, 80), (20, 62, 110), (30, 88, 140), (52, 120, 170), (110, 180, 215), (200, 235, 248)],
    "tropical": [(10, 82, 110), (16, 120, 145), (28, 158, 168), (70, 196, 192), (150, 226, 216), (215, 248, 240)],
    "swamp":    [(20, 38, 28), (30, 54, 36), (44, 74, 48), (66, 100, 62), (110, 140, 88), (160, 180, 120)],
    "lava":     [(56, 12, 8), (104, 26, 10), (160, 52, 14), (214, 104, 26), (245, 170, 50), (255, 226, 120)],
}
WATER_PAL = WATER_STYLES["ocean"]


def procedural_water(size=48, phase=0.0, style="ocean", calm=0.6, wobble=0.9, colors=None):
    """A seamless pixel-art water tile from layered sine waves (integer wavenumbers -> tiles
    perfectly L/R + T/B). `phase` animates the crests; `calm` (0..1) softens the ripples and
    makes bright highlights rarer; `style` picks a palette. Always reads as water."""
    pal = colors or WATER_STYLES.get(style, WATER_PAL)
    Y, X = np.mgrid[0:size, 0:size].astype(float)
    u, v = X / size, Y / size
    amp = 1.0 - 0.5 * calm                          # calmer -> shallower waves
    a = np.sin(2 * np.pi * (2 * v) + amp * wobble * np.sin(2 * np.pi * (1 * u)) + phase)
    b = np.sin(2 * np.pi * (3 * v) - amp * wobble * np.sin(2 * np.pi * (2 * u)) - phase * 1.3)
    field = (0.6 * a + 0.4 * b + 1) / 2             # 0..1
    field = field ** (1 + 1.6 * calm)               # push down -> fewer/softer crests
    idx = np.clip((field * len(pal)).astype(int), 0, len(pal) - 1)
    return Image.fromarray(np.array(pal, np.uint8)[idx], "RGB")


def procedural_water_frames(size=48, frames=8, **kw):
    """Animated seamless water: crests travel as the phase loops (seamless in time + space)."""
    return [procedural_water(size, phase=2 * np.pi * f / frames, **kw) for f in range(frames)]


def _wrap_noise_field(size, cells, seed):
    """Smooth wrapping value-noise field 0..1 at `cells` resolution (periodic -> seamless)."""
    return _pnoise(size, cells, seed, octaves=2)


def procedural_water2(size=32, phase=0.0, style="ocean", colors=None, seed=7, fleck_seed=None):
    """Richer seamless water tile (the upgrade for the 'too large / flat / banded' complaint).

    Built from (a) higher-wavenumber crossed sine swells for *small* ripple motifs, plus
    (b) wrapping low-frequency value noise so a single 32px tile no longer reads as one flat
    cell, plus (c) sparse animated caustic/sparkle flecks. ALL spatial frequencies are integer
    wavenumbers and the noise is periodic, so the tile stays perfectly seamless L/R + T/B; the
    `phase` term only travels the crests in time, so every frame is independently seamless and
    the 8-frame loop closes cleanly. Returns one RGB frame.

    VARIANTS (principle #8, per-cell scatter): `fleck_seed` (defaults to `seed`) re-rolls ONLY
    the sparse caustic-fleck placement, leaving the swell + body-noise field untouched. This is
    deliberate: adjacent ground cells may draw DIFFERENT variants, so variants must be mutually
    tileable. The swell (integer-wavenumber sines) and the body value-noise are the macro
    value structure — if those differed between variants, variant A meeting variant B would show
    a body-value seam. Keeping them identical and varying only the >=2px-inset, isolated 1px
    flecks means there is no continuous structure to break at a variant boundary, so the field
    stays seam-free no matter how variants are scattered. Pass the SAME `seed` and a DIFFERENT
    `fleck_seed` per variant."""
    pal = colors or WATER_STYLES.get(style, WATER_PAL)
    pal = np.array(pal, np.uint8)
    Y, X = np.mgrid[0:size, 0:size].astype(float)
    u, v = X / size, Y / size
    # one gentle large swell gives the surface a readable "current"; smaller crossed ripples
    # add fine motif so a 32px tile doesn't read as a single cell. All wavenumbers integer.
    # phase multipliers MUST be integers so the 8-frame loop closes exactly (phase 0..2pi).
    big = np.sin(2 * np.pi * (1 * v + 1 * u) + phase)            # slow drifting swell
    a = np.sin(2 * np.pi * (3 * v - 1 * u) + phase)
    b = np.sin(2 * np.pi * (4 * u + 2 * v) - phase)
    swell = 0.40 * big + 0.34 * a + 0.26 * b                     # -1..1
    # low-frequency body shading so flat areas vary without exposing the repeat (seamless noise)
    body = _wrap_noise_field(size, 3, seed)
    body = (body - body.min()) / (body.max() - body.min() + 1e-6)
    field = 0.5 + 0.40 * swell + 0.16 * (body - 0.5)            # widen -> use most of the ramp
    field = np.clip(field, 0, 1)
    # Base body shading must NOT reach the brightest palette tone: the field is built from
    # integer-wavenumber sines, so its peaks land at identical positions in every tile and the
    # near-white top colour stamped a regular lattice of bright "+" crests when tiled (violated
    # principles #8/#9). Cap the body at pal[-2] and reserve pal[-1] exclusively for the sparse,
    # hash-scattered flecks below, which alone carry the bright shimmer.
    body_top = len(pal) - 2
    idx = np.clip((field * body_top).round().astype(int), 0, body_top)
    img = pal[idx]
    # animated caustic sparkle: a fixed, hash-scattered set of 1px flecks (NOT a noise-threshold
    # mask, which clustered into a visible lattice + "+" blobs). Positions are drawn from a
    # phase-independent RNG so they DON'T align with the swell field's integer-wavenumber grid;
    # each fleck shimmers by fading its brightness over the loop (its own phase offset), so the
    # tile reads as lively motion not a stamped motif. Density is sparse and flecks stay >=2px off
    # every border (wrap can't fake a seam); the fade is a 1-cycle cosine of `phase`, so the
    # 8-frame loop closes exactly. Flecks are dimmed (blended toward a mid-bright tone, not slammed
    # to white) so they shimmer subtly instead of popping as bright crosses.
    rng = np.random.default_rng((seed if fleck_seed is None else fleck_seed) * 911 + 17)
    n_flecks = max(6, (size * size) // 80)                      # ~12 on a 32px tile (sparse, ~halved vs old)
    px = rng.integers(2, size - 2, n_flecks)                    # >=2px off the wrap border
    py = rng.integers(2, size - 2, n_flecks)
    pphase = rng.uniform(0, 2 * np.pi, n_flecks)                # each fleck shimmers independently
    bright = np.array(pal[-1], float)
    midbright = np.array(pal[max(0, len(pal) - 2)], float)
    for fx, fy, fp in zip(px, py, pphase):
        if field[fy, fx] < 0.5:                                 # only on lit/crest water
            continue
        twinkle = 0.5 + 0.5 * np.cos(phase + fp)               # 0..1, 1-cycle -> loop closes
        if twinkle < 0.45:                                      # off most of the time -> shimmer
            continue
        base = img[fy, fx].astype(float)
        tone = midbright if (fx + fy) & 1 else bright          # vary fleck colour, irregular
        amt = 0.30 + 0.30 * twinkle                            # dim: partial blend, never full white
        img[fy, fx] = np.clip(base + (tone - base) * amt, 0, 255).astype(np.uint8)
    return Image.fromarray(img, "RGB")


def procedural_water2_frames(size=32, frames=8, **kw):
    """Animated richer water: crests + caustics travel as phase loops (seamless space+time).
    Pass `fleck_seed=` to scatter-variant the caustics while staying mutually tileable (see
    procedural_water2). All frames of one variant share the same loop closure (phase 0..2pi)."""
    return [procedural_water2(size, phase=2 * np.pi * f / frames, **kw) for f in range(frames)]


# --------------------------------------------------------------------------- #
#  Curvy shoreline / water-edge transition OVERLAYS (16-direction set)          #
# --------------------------------------------------------------------------- #
def _shore_masks(S, seed=3):
    """Build organic foam masks for the 8 boundary kinds the engine asks for, as float 0..1
    alpha *profiles* measured from the water cell's relevant edge inward. The foam band is
    DEEP, SCALLOPED and feathered so the waterline reads as a soft, rounded, curvy nature edge
    — not a thin straight fringe hugging the square tile border (the owner's "hard square edge"
    complaint). Returns a dict of (S,S) arrays:
      n/e/s/w  : a thick scalloped band (water borders land on that side)
      nw/ne/se/sw : OUTER corners (land wraps the corner) -> a fat rounded quarter-arc of foam
    The engine composites these as additive bright foam on top of the water cell.

    DESIGN (refs: Warcraft II coastlines + dual-grid autotiling): a straight 1px fringe can never
    look organic — the eye needs (a) DEPTH so the band itself is a soft gradient, (b) big LOBES
    (low-k sine) so the inner contour of the foam swells and pinches like a real lapping shoreline,
    and (c) corner tiles whose foam BULGES across the corner so a convex water corner rounds off
    instead of stepping. Scallops on perpendicular edges share the same wavenumber/phase family so
    a foam lobe on the N edge lines up with the lobe on the W edge of the neighbour -> the rounding
    is continuous around the blob rather than restarting at every tile."""
    rs = np.random.RandomState(seed)
    yy, xx = np.mgrid[0:S, 0:S].astype(float)

    DEPTH = 13.0          # band reaches ~40% of the tile -> soft, not a hairline
    AMP = 3.4             # scallop lobe size (was 2.6, briefly 6 = too spiky) -> gentle rounded swell
    K = 2                 # low wavenumber -> ~2 broad lobes per edge, reads as gentle waves
    JIT = 0.8

    def edge_band(dist):
        # COSINE-shaped feathered falloff: smooth round shoulders (a linear ramp tipped the lobes
        # into sharp triangular sawteeth; a raised-cosine rounds the inner contour like real foam).
        t = np.clip(dist / DEPTH, 0, 1)
        return 0.5 + 0.5 * np.cos(np.pi * t)

    def wavy(dist, axis_coord, phase=0.0):
        # the foam's inner edge swells/pinches as a smooth broad bump: subtract a low-freq lobe
        # (rounded by a small power) from the distance -> rounded scalloped contour, not spikes.
        s = np.sin(2 * np.pi * K * axis_coord / S + phase)
        lobe = AMP * np.sign(s) * (np.abs(s) ** 0.7)          # flatter crests -> broader rounded bumps
        wob = lobe + JIT * (rs.rand(*axis_coord.shape) - 0.5)
        return edge_band(dist - wob)

    masks = {}
    # straight edges (water cell, land on the named side) — phases chosen so adjacent edges' lobes
    # meet and round the shared corner rather than colliding into a step.
    masks["n"] = wavy(yy, xx, phase=0.0)
    masks["s"] = wavy((S - 1 - yy), xx, phase=np.pi)
    masks["w"] = wavy(xx, yy, phase=0.0)
    masks["e"] = wavy((S - 1 - xx), yy, phase=np.pi)
    # outer corners: land wraps the corner -> a FAT rounded arc of foam that bulges over the corner,
    # so a convex water corner reads round. Radius ~22 (was 16, gated <16) with a deep falloff.
    def corner(cx, cy):
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        wob = 2.0 * np.sin(2 * np.pi * 2 * (xx + yy) / S) + 0.8 * (rs.rand(S, S) - 0.5)
        t = np.clip((d - wob) / 20.0, 0, 1)
        return (0.5 + 0.5 * np.cos(np.pi * t)) * (d < 22)
    masks["nw"] = corner(0, 0)
    masks["ne"] = corner(S - 1, 0)
    masks["sw"] = corner(0, S - 1)
    masks["se"] = corner(S - 1, S - 1)
    return {k: np.clip(m, 0, 1) for k, m in masks.items()}


def shore_overlay_frames(S=32, frames=4, foam=(232, 247, 255), crest=(255, 255, 255), seed=3):
    """Animated curvy-foam overlays for every boundary direction the engine draws.

    Returns dict[dir] -> list of `frames` RGBA tiles. Foam is a feathered, *wavy* band (organic
    water side); the land/structure side it abuts can stay straight. Across frames the foam
    breathes (alpha pulse) and the bright crest line shifts a pixel, so it reads as lapping
    motion, not flicker. Directions: n/e/s/w (edges) + nw/ne/se/sw (outer corners)."""
    base = _shore_masks(S, seed)
    foam = np.array(foam, np.float64)
    crest = np.array(crest, np.float64)
    out = {}
    for d, m in base.items():
        frs = []
        for f in range(frames):
            ph = 2 * np.pi * f / frames
            pulse = 0.82 + 0.18 * np.sin(ph)             # gentle breathe
            a = (m * pulse)
            rgba = np.zeros((S, S, 4), np.uint8)
            col = foam[None, None, :]
            rgba[..., :3] = col
            rgba[..., 3] = np.clip(a * 235, 0, 235).astype(np.uint8)
            # bright crest only at the very leading lip of the foam (high threshold), nudged by
            # frame -> shimmer. Kept narrow so the band reads as a soft white waterline, not a
            # spiky pure-white sawtooth (a low threshold lit whole lobe tips white).
            peak = m > (0.90 - 0.05 * np.sin(ph))
            rgba[peak, :3] = crest.astype(np.uint8)
            rgba[peak, 3] = 245
            frs.append(Image.fromarray(rgba, "RGBA"))
        out[d] = frs
    return out


# --------------------------------------------------------------------------- #
#  Autotiling — corner (dual-grid) transition tiles between two terrains        #
# --------------------------------------------------------------------------- #
def autotile_corner_set(tile_a, tile_b, edge=(0, 0, 0), edge_w=1):
    """Build the 16 corner-blend tiles for terrain A over terrain B (dual-grid autotiling).
    Each tile encodes which of its 4 corners are A (1) vs B (0): NW,NE,SE,SW as a 4-bit index.
    A pixel is A where the bilinear corner field > 0.5, giving clean diagonal borders; a thin
    `edge` line is drawn at the boundary. Returns a list of 16 RGBA tiles indexed by the bitmask
    bit0=NW, bit1=NE, bit2=SE, bit3=SW."""
    a = np.array(tile_a.convert("RGBA"))
    b = np.array(tile_b.convert("RGBA"))
    S = a.shape[0]
    yy, xx = np.mgrid[0:S, 0:S].astype(float)
    fx, fy = (xx + 0.5) / S, (yy + 0.5) / S          # 0..1 within tile
    tiles = []
    for m in range(16):
        nw, ne, se, sw = (m >> 0) & 1, (m >> 1) & 1, (m >> 2) & 1, (m >> 3) & 1
        field = (nw * (1 - fx) * (1 - fy) + ne * fx * (1 - fy)
                 + sw * (1 - fx) * fy + se * fx * fy)
        inside = field > 0.5
        out = np.where(inside[..., None], a, b)
        if edge_w > 0 and 0 < m < 15:                 # boundary line (skip all-A / all-B)
            from scipy import ndimage
            border = inside & ~ndimage.binary_erosion(inside, iterations=int(edge_w))
            out[border, :3] = np.array(edge, np.uint8)
            out[border, 3] = 255
        tiles.append(Image.fromarray(out.astype(np.uint8), "RGBA"))
    return tiles


def _quad_mask(q, edge_h, edge_v, diag, R=1.0, rc=0.5):
    """Canonical NW quadrant mask (outer corner top-left). edge_h=top neighbour, edge_v=left
    neighbour, diag=NW neighbour. Straight edge if one side touches; convex bulge if isolated;
    concave notch if both sides touch but the diagonal doesn't (47-blob corner rules)."""
    t = (np.arange(q) + 0.5) / q
    A, B = np.meshgrid(t, t)                          # A=x(col), B=y(row); outer corner (0,0)
    if edge_h and edge_v:
        return np.ones((q, q), bool) if diag else ((A * A + B * B) >= rc * rc)
    if edge_h or edge_v:
        return np.ones((q, q), bool)
    return ((1 - A) ** 2 + (1 - B) ** 2) <= R * R


def blob_tile(A_arr, B_arr, nb):
    """One single-grid blob tile: terrain A over B, edges/corners shaped by the 8 neighbours
    `nb` (dict N/S/E/W/NW/NE/SW/SE booleans). Builds 4 quadrants from `_quad_mask`."""
    S = A_arr.shape[0]
    q = S // 2
    out = B_arr.copy()
    for (ys, xs), (eh, ev, dg, fx, fy) in {
        (slice(0, q), slice(0, q)):     (nb["N"], nb["W"], nb["NW"], False, False),
        (slice(0, q), slice(q, S)):     (nb["N"], nb["E"], nb["NE"], True, False),
        (slice(q, S), slice(0, q)):     (nb["S"], nb["W"], nb["SW"], False, True),
        (slice(q, S), slice(q, S)):     (nb["S"], nb["E"], nb["SE"], True, True),
    }.items():
        m = _quad_mask(q, eh, ev, dg)
        if fx:
            m = np.fliplr(m)
        if fy:
            m = np.flipud(m)
        sub = out[ys, xs]
        sub[m] = A_arr[ys, xs][m]
        out[ys, xs] = sub
    return out


def render_blob_map(logical, a_tile, b_tile, oob=0):
    """Single-grid autotiling: render terrain A (1) over B (0) with smooth blob edges. Use a
    fully-transparent `b_tile` to draw A as a rounded patch over an existing map layer."""
    L = np.asarray(logical, int)
    H, W = L.shape
    A = np.array(a_tile.convert("RGBA"))
    B = np.array(b_tile.convert("RGBA"))
    S = A.shape[0]
    out = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0))

    def g(y, x):
        return L[y, x] if (0 <= y < H and 0 <= x < W) else oob
    for y in range(H):
        for x in range(W):
            if L[y, x]:
                nb = {"N": g(y - 1, x), "S": g(y + 1, x), "E": g(y, x + 1), "W": g(y, x - 1),
                      "NW": g(y - 1, x - 1), "NE": g(y - 1, x + 1),
                      "SW": g(y + 1, x - 1), "SE": g(y + 1, x + 1)}
                t = Image.fromarray(blob_tile(A, B, {k: bool(v) for k, v in nb.items()}), "RGBA")
            else:
                t = Image.fromarray(B, "RGBA")
            out.paste(t, (x * S, y * S))
    return out


def blob_tileset_47(a_tile, b_tile):
    """The 47 unique blob tiles (dedup over all 256 neighbour configs) for engine export."""
    A = np.array(a_tile.convert("RGBA"))
    B = np.array(b_tile.convert("RGBA"))
    seen, tiles = {}, []
    for mask in range(256):
        bits = {k: bool(mask & (1 << i)) for i, k in enumerate(["N", "E", "S", "W", "NW", "NE", "SE", "SW"])}
        # a corner only matters if both its edges are set
        for c, (e1, e2) in {"NW": ("N", "W"), "NE": ("N", "E"), "SW": ("S", "W"), "SE": ("S", "E")}.items():
            if not (bits[e1] and bits[e2]):
                bits[c] = False
        key = tuple(bits[k] for k in ["N", "E", "S", "W", "NW", "NE", "SW", "SE"])
        if key not in seen:
            seen[key] = len(tiles)
            tiles.append(Image.fromarray(blob_tile(A, B, bits), "RGBA"))
    return tiles


def render_dual_grid(logical, tiles_a_over_b):
    """Render a logical HxW grid (1 = terrain A, 0 = terrain B) using a corner autotile set.
    Dual grid: each tile sits at a grid *corner* and reads the 4 logical cells around it, so
    A regions get correct rounded/edged borders against B. Returns one RGBA image."""
    L = np.asarray(logical, int)
    H, W = L.shape
    S = tiles_a_over_b[0].size[0]
    out = Image.new("RGBA", (S * (W - 1), S * (H - 1)), (0, 0, 0, 0))
    for ty in range(H - 1):
        for tx in range(W - 1):
            nw, ne, sw, se = L[ty, tx], L[ty, tx + 1], L[ty + 1, tx], L[ty + 1, tx + 1]
            m = (nw << 0) | (ne << 1) | (se << 2) | (sw << 3)
            out.paste(tiles_a_over_b[m], (tx * S, ty * S))
    return out


# --------------------------------------------------------------------------- #
#  Procedural terrain — clean, perfectly-seamless tiles (no diffusion)          #
# --------------------------------------------------------------------------- #
def _pnoise(size, cells, seed, octaves=3):
    """Wrapping value noise 0..1 (periodic -> seamless), summed over octaves."""
    acc = np.zeros((size, size))
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        c = max(2, cells * (2 ** o))
        rng = np.random.default_rng(seed + o)
        g = rng.random((c, c))
        t = np.linspace(0, c, size, endpoint=False)
        i0 = np.floor(t).astype(int) % c
        i1 = (i0 + 1) % c
        f = t - np.floor(t)
        f = f * f * (3 - 2 * f)
        gx = g[:, i0] * (1 - f)[None, :] + g[:, i1] * f[None, :]   # (c, size)
        out = gx[i0, :] * (1 - f)[:, None] + gx[i1, :] * f[:, None]
        acc += amp * out
        tot += amp
        amp *= 0.5
    return acc / tot


TERRAIN_PAL = {
    "grass":  [(34, 68, 34), (44, 92, 42), (58, 120, 52), (84, 150, 66), (120, 178, 86)],
    "dirt":   [(58, 40, 26), (78, 54, 34), (98, 70, 44), (120, 90, 58), (146, 114, 78)],
    "sand":   [(150, 130, 84), (176, 156, 104), (198, 178, 126), (216, 198, 150), (232, 218, 176)],
}


def procedural_terrain(kind="grass", size=32, seed=0, speck_seed=None):
    """Clean seamless grass/dirt/sand from wrapping noise + sparse speck highlights.

    VARIANTS (principle #8, per-cell scatter): `speck_seed` (defaults to `seed + 99`) re-rolls
    ONLY the sparse speckle/tuft/pebble layer, leaving the base value-noise body (`n`) untouched.
    This keeps variants mutually tileable: adjacent ground cells may draw DIFFERENT variants, and
    the body noise is the macro value field — if it differed between variants, variant A meeting
    variant B would show a value seam at the shared border. Holding the body field identical and
    varying only the thresholded high-frequency specks means there is no continuous large-scale
    structure to break at a variant boundary, so the field stays seam-free however variants are
    scattered. Pass the SAME `seed` and a DIFFERENT `speck_seed` per variant."""
    pal = TERRAIN_PAL.get(kind, TERRAIN_PAL["grass"])
    n = _pnoise(size, 4, seed, octaves=3)
    n = (n - n.min()) / (n.max() - n.min() + 1e-6)
    idx = np.clip((n * (len(pal) - 1)).round().astype(int), 0, len(pal) - 1)
    img = np.array(pal, np.uint8)[idx]
    # Specks: interior placement comes from `speck_seed` (varies per variant); but the 1px BORDER
    # ring is always derived from the BASE seed (seed + 99) so every variant shares an identical
    # edge ring. That makes variants mutually tileable EXACTLY as well as the base tiles tile with
    # themselves (variant-boundary border delta == base self-wrap delta), with zero extra seam.
    base_sp = _pnoise(size, 8, seed + 99, octaves=1)
    var_sp = base_sp if speck_seed is None else _pnoise(size, 8, speck_seed, octaves=1)
    sp = var_sp.copy()
    border = np.zeros((size, size), bool)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    sp[border] = base_sp[border]          # shared edge ring across all variants
    img[sp > 0.80] = pal[-1]
    img[sp < 0.12] = pal[0]
    return Image.fromarray(img, "RGB")


def procedural_stone(size=32, cells=5, seed=0, mortar=(40, 38, 42)):
    """Seamless cobblestone: toroidal Voronoi cells (jittered grid points) with mortar lines."""
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.arange(cells), np.arange(cells))
    jitter = (rng.random((cells, cells, 2)) - 0.5) * 0.7
    px = ((gx + 0.5) / cells + jitter[:, :, 0] / cells) % 1.0
    py = ((gy + 0.5) / cells + jitter[:, :, 1] / cells) % 1.0
    pts = np.stack([px.ravel(), py.ravel()], 1)
    shade = 0.55 + 0.45 * rng.random(len(pts))               # per-stone grey
    Y, X = np.mgrid[0:size, 0:size].astype(float)
    u, v = X / size, Y / size
    d2 = np.full((size, size), 9.0)
    d2b = np.full((size, size), 9.0)
    lab = np.zeros((size, size), int)
    for k, (qx, qy) in enumerate(pts):
        dx = np.abs(u - qx); dx = np.minimum(dx, 1 - dx)     # wrap
        dy = np.abs(v - qy); dy = np.minimum(dy, 1 - dy)
        dd = dx * dx + dy * dy
        closer = dd < d2
        d2b = np.where(closer, d2, np.minimum(d2b, dd))
        d2 = np.where(closer, dd, d2)
        lab = np.where(closer, k, lab)
    g = (shade[lab] * 210).astype(np.uint8)
    img = np.stack([g, g, (g * 1.02).clip(0, 255).astype(np.uint8)], 2)  # cool grey
    border = (np.sqrt(d2b) - np.sqrt(d2)) < (0.9 / size)     # cell edges -> mortar
    img[border] = np.array(mortar, np.uint8)
    return Image.fromarray(img, "RGB")


def animated_island(top_tile, logical, frames=12, size=48, style="ocean", calm=0.7,
                    edge=(20, 40, 74)):
    """Animated terrain scene: `top_tile` (e.g. grass) as land over rippling water, autotiled
    so the coastline rounds/blends. Each frame rebuilds the corner set with that water phase ->
    water laps the island while the land stays put. Returns RGBA frames."""
    a = top_tile.convert("RGBA").resize((size, size), Image.NEAREST)
    out = []
    for f in range(frames):
        water = procedural_water(size, phase=2 * np.pi * f / frames, style=style, calm=calm)
        tiles = autotile_corner_set(a, water, edge=edge, edge_w=1)
        out.append(render_dual_grid(logical, tiles).convert("RGB"))
    return out


def make_pond(frames, cols, rows, scale=1):
    """Tile each frame into a cols×rows grid. Returns the pond frames (RGB)."""
    out = []
    for fr in frames:
        if scale > 1:
            fr = fr.resize((fr.width * scale, fr.height * scale), Image.NEAREST)
        W, H = fr.size
        pond = Image.new("RGB", (W * cols, H * rows))
        for r in range(rows):
            for c in range(cols):
                pond.paste(fr, (c * W, r * H))
        out.append(pond)
    return out


def seam_check(tile, n=3):
    """Tile n×n (no animation) to eyeball seams."""
    return make_pond([tile.convert("RGB")], n, n)[0]
