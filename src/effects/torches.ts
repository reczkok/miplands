import { instances, materials, meshPool } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { quat } from 'wgpu-matrix';

/** How many sculpted 3D torches render around the player at once. */
const MOST = 64;
/** 1/64-cell modeling grid unit. */
const G = 1 / 64;
/** Outward lean baked into the wall-mounted torch shaft & iron basket (~26°). */
const TILT = 0.46;
const SIN_T = Math.sin(TILT);
const COS_T = Math.cos(TILT);

/** Flame base in 1/64 grid units for floor vs wall torches (wall local +z points away from wall). */
const FLOOR_FLAME_Y = 40 * G;
const WALL_PIVOT_Y = 9;
const WALL_PIVOT_Z = 9;
const WALL_FLAME_Y = (WALL_PIVOT_Y + 37 * COS_T) * G;
const WALL_FLAME_Z = (WALL_PIVOT_Z + 37 * SIN_T) * G;
/** Main flame tongue height in world cells (22 grid units). */
const MAIN_FLAME_H = 22 * G;

/** Material/tongue tags stored in vertex `uv.x`. */
const MAT_OAK = 0;
const MAT_IRON = 1;
const MAT_COAL_DARK = 2;
const MAT_COAL_GLOW = 3;
const MAT_FLAME_MAIN = 4;
const MAT_FLAME_SIDE_A = 5;
const MAT_FLAME_SIDE_B = 6;

const srgb = (hex: number): readonly [number, number, number] => {
  const c = (shift: number) => {
    const v = ((hex >>> shift) & 0xff) / 255;
    return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
  };
  return [c(16), c(8), c(0)];
};

/** Actual Bracken oak bark pigments (`#55463e`, `#70533f`, `#805f49`) in linear RGB. */
const OAK_DARK = d.vec3f(...srgb(0x55463e));
const OAK_MID = d.vec3f(...srgb(0x70533f));
const OAK_LIGHT = d.vec3f(...srgb(0x805f49));
const IRON_DARK = d.vec3f(0.068, 0.058, 0.054);
const IRON_LIP = d.vec3f(0.108, 0.098, 0.092);
const COAL_CRUST = d.vec3f(0.022, 0.018, 0.018);

type Vec3 = [number, number, number];
type Quat4 = Float32Array;

const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (v: Vec3): Vec3 => {
  const l = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / l, v[1] / l, v[2] / l];
};

/** Lightweight hard-edged indexed geometry builder with per-face normals and `(matTag, toneOrH)` UVs. */
function builder() {
  const positions: Vec3[] = [];
  const normals: Vec3[] = [];
  const uvs: [number, number][] = [];
  const indices: number[] = [];

  const tri = (a: Vec3, b: Vec3, c: Vec3, tag: number, ua: number, ub: number, uc: number) => {
    const n = norm(cross(sub(b, a), sub(c, a)));
    const base = positions.length;
    positions.push(a, b, c);
    normals.push(n, n, n);
    uvs.push([tag, ua], [tag, ub], [tag, uc]);
    indices.push(base, base + 1, base + 2);
  };

  /** Adds a CCW outward quad `(a, b, c, d)` with flat normal. */
  const quad = (a: Vec3, b: Vec3, c: Vec3, dPt: Vec3, tag: number, ta: number, tb = ta, tc = ta, td = ta) => {
    const n = norm(cross(sub(b, a), sub(c, a)));
    const base = positions.length;
    positions.push(a, b, c, dPt);
    normals.push(n, n, n, n);
    uvs.push([tag, ta], [tag, tb], [tag, tc], [tag, td]);
    indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
  };

  /** Adds a closed axis-aligned box in 1/64-grid coordinates, optionally transformed by `xf`. */
  const box = (
    x0: number,
    y0: number,
    z0: number,
    x1: number,
    y1: number,
    z1: number,
    tag: number,
    tone: number | ((face: number) => [number, number]),
    xf?: (p: Vec3) => Vec3,
  ) => {
    const pt = (x: number, y: number, z: number): Vec3 => {
      const p: Vec3 = [x * G, y * G, z * G];
      return xf ? xf(p) : p;
    };
    const [p000, p100, p110, p010] = [pt(x0, y0, z0), pt(x1, y0, z0), pt(x1, y1, z0), pt(x0, y1, z0)];
    const [p001, p101, p111, p011] = [pt(x0, y0, z1), pt(x1, y0, z1), pt(x1, y1, z1), pt(x0, y1, z1)];
    const f = (id: number): [number, number] => (typeof tone === 'function' ? tone(id) : [tag, tone]);
    const emit = (id: number, a: Vec3, b: Vec3, c: Vec3, dPt: Vec3) => {
      const [tg, tn] = f(id);
      quad(a, b, c, dPt, tg, tn);
    };
    emit(0, p001, p101, p111, p011); // +z
    emit(1, p100, p000, p010, p110); // -z
    emit(2, p101, p100, p110, p111); // +x
    emit(3, p000, p001, p011, p010); // -x
    emit(4, p011, p111, p110, p010); // +y
    emit(5, p000, p100, p101, p001); // -y
  };

  /** 8-vertex clipped-square octagon in XZ at `(cx, y, cz)` with `halfW` and corner `clip`. */
  const octRing = (y: number, halfW: number, clip = 1, cx = 0, cz = 0, xf?: (p: Vec3) => Vec3): Vec3[] => {
    const c = Math.max(0, Math.min(clip, halfW * 0.45));
    const h = halfW;
    const raw: [number, number][] = [
      [h - c, h],
      [-h + c, h],
      [-h, h - c],
      [-h, -h + c],
      [-h + c, -h],
      [h - c, -h],
      [h, -h + c],
      [h, h - c],
    ];
    return raw.map(([rx, rz]) => {
      const p: Vec3 = [(cx + rx) * G, y * G, (cz + rz) * G];
      return xf ? xf(p) : p;
    });
  };

  /** Lofts stacked closed polygon rings with outward CCW faces and caps. */
  const loft = (
    rings: readonly Vec3[][],
    tag: number,
    toneFor: (ringIdx: number, faceIdx: number) => number,
    capBottom = true,
    capTop = true,
  ) => {
    const n = rings[0]!.length;
    for (let r = 0; r < rings.length - 1; r++) {
      const a = rings[r]!;
      const b = rings[r + 1]!;
      for (let i = 0; i < n; i++) {
        const j = (i + 1) % n;
        // Ring vertices wind CCW when viewed from +y (a[i] -> a[j] goes left-to-right from outside -> CCW outward is a[j], a[i], b[i], b[j])
        quad(a[j]!, a[i]!, b[i]!, b[j]!, tag, toneFor(r, i));
      }
    }
    if (capBottom) {
      const bot = rings[0]!;
      for (let i = 1; i < n - 1; i++) tri(bot[0]!, bot[i]!, bot[i + 1]!, tag, toneFor(0, 0), toneFor(0, 0), toneFor(0, 0));
    }
    if (capTop) {
      const top = rings[rings.length - 1]!;
      for (let i = 1; i < n - 1; i++) tri(top[0]!, top[i + 1]!, top[i]!, tag, toneFor(rings.length - 1, 0), toneFor(rings.length - 1, 0), toneFor(rings.length - 1, 0));
    }
  };

  /** Adds a stepped voxel flame tongue whose vertices carry normalized height `h` in `uv.y`. */
  const addTongue = (
    tag: number,
    scale: number,
    yawRad: number,
    rootX: number,
    rootY: number,
    rootZ: number,
  ) => {
    const sections: readonly [h: number, halfW: number, cx: number, cz: number][] = [
      [0, 5, 0, 0],
      [5, 6, 0, 0],
      [10, 4, 1, 0],
      [15, 3, 2, -1],
      [19, 2, 1, -1],
      [22, 1, 2, -1],
    ];
    const maxH = 22;
    const cy = Math.cos(yawRad);
    const sy = Math.sin(yawRad);
    const xf = (gx: number, gy: number, gz: number): Vec3 => {
      const lx = gx * scale;
      const lz = gz * scale;
      const rx = lx * cy + lz * sy;
      const rz = -lx * sy + lz * cy;
      return [(rootX + rx) * G, (rootY + gy * scale) * G, (rootZ + rz) * G];
    };
    const ringAt = (y: number, hw: number, cx: number, cz: number): Vec3[] => {
      const c = Math.max(0.4, hw * 0.28);
      const pts: [number, number][] = [
        [cx + hw - c, cz + hw],
        [cx - hw + c, cz + hw],
        [cx - hw, cz + hw - c],
        [cx - hw, cz - hw + c],
        [cx - hw + c, cz - hw],
        [cx + hw - c, cz - hw],
        [cx + hw, cz - hw + c],
        [cx + hw, cz + hw - c],
      ];
      return pts.map(([px, pz]) => xf(px, y, pz));
    };

    for (let s = 0; s < sections.length - 1; s++) {
      const [y0, w0, cx0, cz0] = sections[s]!;
      const [y1, w1, cx1, cz1] = sections[s + 1]!;
      const h0 = y0 / maxH;
      const h1 = y1 / maxH;
      const bot = ringAt(y0, w0, cx0, cz0);
      const top = ringAt(y1, w0, cx0, cz0);
      // Vertical walls holding footprint `w0` cleanly from `y0` to `y1`
      for (let i = 0; i < 8; i++) {
        const j = (i + 1) % 8;
        quad(bot[j]!, bot[i]!, top[i]!, top[j]!, tag, h0, h0, h1, h1);
      }
      // Horizontal stepped ledge connecting `w0` to next section `w1` (same winding yields +Y when stepping in, -Y when flaring out)
      const nextBot = ringAt(y1, w1, cx1, cz1);
      if (w1 !== w0) {
        for (let i = 0; i < 8; i++) {
          const j = (i + 1) % 8;
          quad(top[j]!, top[i]!, nextBot[i]!, nextBot[j]!, tag, h1, h1, h1, h1);
        }
      }
      if (s === 0) {
        for (let i = 1; i < 7; i++) tri(bot[0]!, bot[i]!, bot[i + 1]!, tag, 0, 0, 0);
      }
    }
    // Cap top of last section
    const [yLast, wLast, cxLast, czLast] = sections[sections.length - 1]!;
    const cap = ringAt(yLast, wLast, cxLast, czLast);
    for (let i = 1; i < 7; i++) tri(cap[0]!, cap[i + 1]!, cap[i]!, tag, 1, 1, 1);
  };

  /** Adds the shared torch head: carved oak handle, two iron bands, flared socket, 4 open curved iron prongs, and 3 glowing coal chunks. */
  const addTorchBody = (xf?: (p: Vec3) => Vec3) => {
    // 1. Sculpted oak handle (clipped-square octagons with one lighter vertical grain strip)
    const handleSpec: readonly [number, number][] = [
      [3, 3],
      [6, 4],
      [13, 4],
      [16, 3],
      [30, 3],
      [32, 4],
      [35, 4],
    ];
    loft(
      handleSpec.map(([y, hw]) => octRing(y, hw, 1, 0, 0, xf)),
      MAT_OAK,
      (r, f) => {
        // Lighter oak grain running along two adjacent faces with staggered heights
        if (f === 0 && r >= 1 && r <= 4) return 0.92;
        if (f === 1 && r >= 2 && r <= 5) return 0.88;
        return (f & 1) === 0 ? 0.48 : 0.2;
      },
    );

    // 2. Two projecting forged-iron grip bands (y=9..12 and y=28..31)
    loft([octRing(9, 5, 1, 0, 0, xf), octRing(12, 5, 1, 0, 0, xf)], MAT_IRON, (_, f) => ((f & 1) === 0 ? 0.25 : 0.08));
    loft([octRing(28, 4.2, 1, 0, 0, xf), octRing(31, 4.2, 1, 0, 0, xf)], MAT_IRON, (_, f) => ((f & 1) === 0 ? 0.28 : 0.1));

    // 3. Flared wrought-iron socket (y=32..36, half-width 4 -> 7) with forged rim highlight
    loft(
      [octRing(32, 4, 1, 0, 0, xf), octRing(35, 6.8, 1.5, 0, 0, xf), octRing(36.2, 7.2, 1.5, 0, 0, xf)],
      MAT_IRON,
      (r) => (r >= 1 ? 0.85 : 0.2),
    );

    // 4. Four open swept 2×3 forged iron basket prongs curving out to radius 9 at y=42 then inward to y=44/46
    for (let k = 0; k < 4; k++) {
      const ang = (k * Math.PI) / 2 + Math.PI / 4;
      const ca = Math.cos(ang);
      const sa = Math.sin(ang);
      const topY = k % 2 === 0 ? 46 : 44;
      const prongRingsSpec: readonly [y: number, rad: number, w: number, t: number][] = [
        [35, 5.2, 1.2, 1.4],
        [38.5, 7.4, 1.15, 1.3],
        [42, 8.8, 1.05, 1.2],
        [topY, 7.8, 0.85, 1.0],
      ];
      const rings = prongRingsSpec.map(([y, rad, w, t]) => {
        // Local 4-corner rib section oriented radially outward along (ca, sa)
        const tx = -sa;
        const tz = ca;
        const pts: [number, number][] = [
          [rad + t, w],
          [rad - t, w],
          [rad - t, -w],
          [rad + t, -w],
        ];
        return pts.map(([rr, ww]) => {
          const p: Vec3 = [(ca * rr + tx * ww) * G, y * G, (sa * rr + tz * ww) * G];
          return xf ? xf(p) : p;
        });
      });
      loft(rings, MAT_IRON, (r) => (r >= 2 ? 0.82 : 0.15));
    }

    // 5. Three jagged coal chunks seated inside the iron basket (dark upper crust + glowing inward cut faces)
    const coals: readonly [cx: number, cy: number, cz: number, w: number, h: number][] = [
      [-3, 38, 0, 7, 5],
      [3, 39, -2, 6, 4],
      [1, 38, 3, 5, 5],
    ];
    for (const [cx, cy, cz, w, h] of coals) {
      const hw = w * 0.5;
      box(
        cx - hw,
        cy - 1,
        cz - hw,
        cx + hw,
        cy + h - 1,
        cz + hw,
        MAT_COAL_DARK,
        (face) => {
          // Top face stays dark charred crust; lower/inward cut faces glow incandescent orange through the basket bars
          if (face === 4) return [MAT_COAL_DARK, 0.05];
          const inward =
            (face === 2 && cx < 0) ||
            (face === 3 && cx > 0) ||
            (face === 0 && cz <= 0) ||
            (face === 1 && cz > 0) ||
            face === 5;
          return inward ? [MAT_COAL_GLOW, 0.9] : [MAT_COAL_DARK, 0.35];
        },
        xf,
      );
    }
  };

  /** Builds a closed polygonal prism (used for the wall sconce triangular gusset). */
  const addGusset = (halfW: number) => {
    // Side profile in (z, y): (2, 3), (12, 11), (2, 13)
    const pts: readonly [number, number][] = [
      [2, 3],
      [12, 11],
      [2, 13],
    ];
    const side = (x: number) => pts.map(([z, y]): Vec3 => [x * G, y * G, z * G]);
    const L = side(-halfW);
    const R = side(halfW);
    tri(R[0]!, R[2]!, R[1]!, MAT_IRON, 0.22, 0.22, 0.22);
    tri(L[0]!, L[1]!, L[2]!, MAT_IRON, 0.22, 0.22, 0.22);
    for (let i = 0; i < 3; i++) {
      const j = (i + 1) % 3;
      quad(R[i]!, R[j]!, L[j]!, L[i]!, MAT_IRON, i === 1 ? 0.72 : 0.16);
    }
  };

  const build = (): meshPool.MeshData => {
    const pos = new Float32Array(positions.length * 3);
    const nrm = new Float32Array(normals.length * 3);
    const uv = new Float32Array(uvs.length * 2);
    for (let i = 0; i < positions.length; i++) {
      const p = positions[i]!;
      const n = normals[i]!;
      const u = uvs[i]!;
      pos[i * 3] = p[0];
      pos[i * 3 + 1] = p[1];
      pos[i * 3 + 2] = p[2];
      nrm[i * 3] = n[0];
      nrm[i * 3 + 1] = n[1];
      nrm[i * 3 + 2] = n[2];
      uv[i * 2] = u[0];
      uv[i * 2 + 1] = u[1];
    }
    return {
      positions: pos,
      normals: nrm,
      uvs: uv,
      indices: Uint32Array.from(indices),
      material: { color: [1, 1, 1, 1], roughness: 1, metallic: 0, emission: [0, 0, 0], textures: {} },
    };
  };

  return { box, octRing, loft, addTorchBody, addTongue, addGusset, build };
}

/** Builds the complete sculpted floor torch + complete sculpted wall sconce torch on the 1/64-cell grid. */
function buildTorchMeshes() {
  // Floor torch: octagonal iron plinth + upright handle/basket/coals + 3-tongue stepped flame
  const f = builder();
  const footSpec: readonly [number, number][] = [
    [0, 8],
    [2, 8],
    [4, 6],
    [6, 4],
  ];
  f.loft(
    footSpec.map(([y, hw]) => f.octRing(y, hw, 1.5)),
    MAT_IRON,
    (r) => (r === 1 ? 0.72 : 0.18),
  );
  f.addTorchBody();
  f.addTongue(MAT_FLAME_MAIN, 1.0, 0, 0, 40, 0);
  f.addTongue(MAT_FLAME_SIDE_A, 0.62, Math.PI * 0.5, -4, 40, 1);
  f.addTongue(MAT_FLAME_SIDE_B, 0.43, (230 * Math.PI) / 180, 3, 40, 3);

  // Wall torch: wall plate at z=0, two rivets, triangular gusset, .46 rad leaned shaft/basket/coals, vertical flame above coals
  const w = builder();
  w.box(-6.5, 1.5, 0, 6.5, 20.5, 2, MAT_IRON, (face) => [MAT_IRON, face === 0 ? 0.35 : 0.16]);
  w.box(-1.5, 16, 2, 1.5, 19, 3.4, MAT_IRON, 0.85);
  w.box(-1.5, 3, 2, 1.5, 6, 3.4, MAT_IRON, 0.85);
  w.addGusset(2);
  const lean = (p: Vec3): Vec3 => {
    const dy = p[1] - 3 * G;
    const dz = p[2];
    return [
      p[0],
      WALL_PIVOT_Y * G + dy * COS_T - dz * SIN_T,
      WALL_PIVOT_Z * G + dy * SIN_T + dz * COS_T,
    ];
  };
  w.addTorchBody(lean);
  const fy = WALL_FLAME_Y / G;
  const fz = WALL_FLAME_Z / G;
  w.addTongue(MAT_FLAME_MAIN, 1.0, 0, 0, fy, fz);
  w.addTongue(MAT_FLAME_SIDE_A, 0.62, Math.PI * 0.5, -4, fy, fz + 1);
  w.addTongue(MAT_FLAME_SIDE_B, 0.43, (230 * Math.PI) / 180, 3, fy, fz + 3);

  return { floor: f.build(), wall: w.build() };
}

/** Smooth piecewise linear color ramp over normalized height `h` in `[0, 1]`. */
const flameRamp = (h: number, side: boolean) => {
  'use gpu';
  const s = std.saturate(std.select(h, h * 0.72 + 0.34, side));
  const c0 = d.vec3f(3.4, 2.25, 0.78);
  const c1 = d.vec3f(5.0, 3.8, 1.65);
  const c2 = d.vec3f(3.4, 1.15, 0.12);
  const c3 = d.vec3f(1.8, 0.29, 0.035);
  const c4 = d.vec3f(0.78, 0.065, 0.016);
  let col = std.mix(c0, c1, std.smoothstep(0, 0.2, s));
  col = std.mix(col, c2, std.smoothstep(0.2, 0.47, s));
  col = std.mix(col, c3, std.smoothstep(0.47, 0.76, s));
  col = std.mix(col, c4, std.smoothstep(0.76, 1, s));
  return col;
};

/**
 * Single sculpted torch kind: hardware stays crisp & static, while tagged flame tongue vertices
 * deform organically in `deform` driven by one per-instance `dance = (dx, dz, f, b)` host vec4f.
 */
const TorchKind = instances.define('Torch', {
  host: { dance: d.vec4f },
  deform: (vertex, instance) => {
    'use gpu';
    const tag = vertex.uv.x;
    const p = d.vec3f(vertex.position);
    if (tag < 3.5) return p;
    const h = std.saturate(vertex.uv.y);
    const h2 = h * h;
    const dx = instance.dance.x;
    const dz = instance.dance.y;
    const f = instance.dance.z;
    const b = instance.dance.w;
    let tongueH = d.f32(MAIN_FLAME_H);
    let extraBend = d.f32(0);
    let extraLift = d.f32(0);
    if (tag > 4.5 && tag < 5.5) {
      tongueH = d.f32(MAIN_FLAME_H * 0.62);
      extraBend = 0.02 * b * h2;
      extraLift = 0.035 * b * h;
    } else if (tag >= 5.5) {
      tongueH = d.f32(MAIN_FLAME_H * 0.43);
      extraBend = -0.02 * b * h2;
      extraLift = -0.035 * b * h;
    }
    return d.vec3f(p.x + h2 * dx + extraBend, p.y + h * tongueH * 0.2 * f + extraLift, p.z + h2 * dz - extraBend * 0.65);
  },
  deformShadow: false,
  bounds: (_instance, base) => {
    'use gpu';
    return { center: d.vec3f(base.center), radius: base.radius + 0.14 };
  },
  material: (pixel) => {
    'use gpu';
    const tag = pixel.point.uv.x;
    const v = std.saturate(pixel.point.uv.y);
    const f = pixel.instance.dance.z;
    if (tag < 0.5) {
      // Sculpted Bracken oak shaft
      const oak = std.mix(std.mix(OAK_DARK, OAK_MID, std.smoothstep(0, 0.55, v)), OAK_LIGHT, std.smoothstep(0.55, 1, v));
      return materials.matte(oak);
    }
    if (tag < 1.5) {
      // Forged wrought iron collar, cage prongs, and sconce plate
      const iron = materials.glossy(std.mix(IRON_DARK, IRON_LIP, v), 0.62);
      iron.metallic = 0.62;
      return iron;
    }
    if (tag < 2.5) {
      // Dark charred coal crust with faint bottom warmth
      const crust = materials.matte(COAL_CRUST);
      crust.emission = d.vec3f(0.45, 0.08, 0.01) * (v * (0.65 + 0.35 * f));
      return crust;
    }
    if (tag < 3.5) {
      // Exposed incandescent coal cut face gleaming through the iron prongs
      const heat = 0.85 + 0.35 * f;
      return materials.glow(d.vec3f(2.4, 0.62, 0.06) * heat, 1);
    }
    // Animated multi-tongue voxel flame: white-gold lower heart -> amber -> crimson tip
    const sectorBias = (pixel.point.normal.x * 0.6 + pixel.point.normal.z * 0.4) * 0.08;
    const col = flameRamp(v + sectorBias, tag > 4.5);
    return materials.glow(col * (0.94 + 0.22 * f), 1);
  },
});

const WALLS = [
  [-1, 0, 1, 0, Math.PI * 0.5],
  [1, 0, -1, 0, -Math.PI * 0.5],
  [0, -1, 0, 1, 0],
  [0, 1, 0, -1, Math.PI],
] as const;

export interface TorchPose {
  wall: boolean;
  px: number;
  py: number;
  pz: number;
  yaw: number;
  dx: number;
  dz: number;
  f: number;
  b: number;
  lightPos: [number, number, number];
  sparkPos: [number, number, number];
  intensity: number;
  color: [number, number, number];
}

export function createTorchPose(): TorchPose {
  return {
    wall: false,
    px: 0,
    py: 0,
    pz: 0,
    yaw: 0,
    dx: 0,
    dz: 0,
    f: 0,
    b: 0,
    lightPos: [0, 0, 0],
    sparkPos: [0, 0, 0],
    intensity: 16,
    color: [1, 0.55, 0.22],
  };
}

/**
 * Evaluates a torch's mount, organic multi-harmonic flame flicker `(dx, dz, f, b)`, dancing light
 * position/intensity/color (70% up the deformed main tongue), and spark emitter tip (95%) into
 * `out` with zero heap allocations using the exact integer cell `(x, y, z)`.
 */
export function sampleTorch(
  x: number,
  y: number,
  z: number,
  t: number,
  solid: (cx: number, cy: number, cz: number) => boolean,
  out: TorchPose,
): TorchPose {
  const twoPi = Math.PI * 2;
  const p = (((1.7 * x + 2.9 * y + 3.1 * z) % twoPi) + twoPi) % twoPi;
  // Calm, cozy multi-harmonic firelight breath (slow organic drift, zero high-frequency strobing)
  const f =
    0.62 * Math.sin(2.5 * t + p + 0.45 * Math.sin(1.05 * t + p)) +
    0.28 * Math.sin(5.4 * t + 1.9 * p) +
    0.10 * Math.sin(9.1 * t - 0.7 * p);
  const dx = 0.024 * Math.sin(2.7 * t + p) + 0.007 * Math.sin(5.9 * t - 1.6 * p);
  const dz = 0.018 * Math.sin(2.3 * t - p) + 0.006 * Math.sin(5.1 * t + p);
  const b = Math.sin(3.9 * t + 1.4 * p);

  out.wall = false;
  out.px = x + 0.5;
  out.py = y;
  out.pz = z + 0.5;
  out.yaw = 0;

  if (!solid(x, y - 1, z)) {
    for (const [wx, wz, nx, nz, yaw] of WALLS) {
      if (solid(x + wx, y, z + wz)) {
        out.wall = true;
        out.px = x + 0.5 - nx * 0.5;
        out.py = y;
        out.pz = z + 0.5 - nz * 0.5;
        out.yaw = yaw;
        break;
      }
    }
  }

  out.dx = dx;
  out.dz = dz;
  out.f = f;
  out.b = b;

  // Compute exact world position at height fraction `h` up the deformed main flame tongue
  const cy = Math.cos(out.yaw);
  const sy = Math.sin(out.yaw);
  const baseY = out.wall ? WALL_FLAME_Y : FLOOR_FLAME_Y;
  const baseZ = out.wall ? WALL_FLAME_Z : 0;

  const atH = (h: number, dst: [number, number, number]) => {
    const h2 = h * h;
    const lx = h2 * dx;
    const ly = baseY + h * MAIN_FLAME_H * (1 + 0.14 * f);
    const lz = baseZ + h2 * dz;
    dst[0] = out.px + lx * cy + lz * sy;
    dst[1] = out.py + ly;
    dst[2] = out.pz - lx * sy + lz * cy;
  };
  atH(0.7, out.lightPos);
  atH(0.95, out.sparkPos);

  out.intensity = 16 * (1 + 0.11 * f);
  const warm = 0.5 + 0.5 * f;
  out.color[0] = 1;
  out.color[1] = 0.56 + 0.06 * warm;
  out.color[2] = 0.20 + 0.06 * warm;
  return out;
}

const UP: [number, number, number] = [0, 1, 0];

/**
 * Renders placed torches as sculpted 1/64-grid floor or wall-sconce models with baked animated
 * 3-tongue voxel flames driven by one `vec4f` per torch.
 */
export function create(root: TgpuRoot) {
  const { floor, wall } = buildTorchMeshes();
  const pool = meshPool.create(root, meshPool.roomFor([floor, wall]));
  const [floorShape, wallShape] = pool.add({ meshes: [floor, wall], images: [] }).meshes;
  const set = instances.create(root, pool, { kind: TorchKind, capacity: MOST * 2 });
  const floorSlots = Array.from({ length: MOST }, () => set.add(floorShape!, { scale: 0 }));
  const wallSlots = Array.from({ length: MOST }, () => set.add(wallShape!, { scale: 0 }));
  const { position, scale, rotation, dance } = set.fields;
  const rotQ: Quat4 = quat.create();
  const pose = createTorchPose();
  let lastFloor = 0;
  let lastWall = 0;

  return {
    renderer: set.renderer(),

    /** Updates every visible torch (floor + wall) from reusable integer cell tuples without allocating. */
    update(cells: readonly (readonly [number, number, number])[], count: number, solid: (cx: number, cy: number, cz: number) => boolean, time: number) {
      const shown = Math.min(count, MOST);
      if (shown === 0 && lastFloor === 0 && lastWall === 0) return;

      let nf = 0;
      let nw = 0;
      for (let i = 0; i < shown; i++) {
        const [x, y, z] = cells[i]!;
        sampleTorch(x, y, z, time, solid, pose);
        const id = pose.wall ? wallSlots[nw++]! : floorSlots[nf++]!;
        position.set(id, pose.px, pose.py, pose.pz);
        scale.set(id, 1, 1, 1);
        quat.fromAxisAngle(UP, pose.yaw, rotQ);
        rotation.write(id, rotQ);
        dance.set(id, pose.dx, pose.dz, pose.f, pose.b);
      }

      for (let i = nf; i < lastFloor; i++) scale.set(floorSlots[i]!, 0, 0, 0);
      for (let i = nw; i < lastWall; i++) scale.set(wallSlots[i]!, 0, 0, 0);
      set.flush();
      lastFloor = nf;
      lastWall = nw;
    },

    destroy() {
      set.destroy();
      pool.destroy();
    },
  };
}
