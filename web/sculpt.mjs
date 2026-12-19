// The Keeper of Oaths. Original procedural sculpture, all dimensions in head units.
// Regenerate with pnpm run model. Nothing here is executed on a player's display.
import * as T from "three";
import { GLTFExporter } from "three/addons/exporters/GLTFExporter.js";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { writeFileSync } from "node:fs";
globalThis.FileReader = class {
  async readAsArrayBuffer(blob) {
    this.result = await blob.arrayBuffer();
    this.onloadend();
  }
};
const { sin, cos, pow, PI, sqrt, abs, max, exp } = Math;
const V = T.Vector3,
  G = T.Group;
const root = new G();
root.name = "Oracle";
function material(name, color, metalness = 0.1, roughness = 0.45, emissive = 0) {
  const m = new T.MeshStandardMaterial({
    color,
    metalness,
    roughness,
    emissive,
    side: T.DoubleSide,
  });
  m.name = name;
  return m;
}
const bronze = material("Aged electrum", 0xffbd65, 0.69, 0.27, 0x37200c);
const light = material("Pale gold", 0xffdfa2, 0.55, 0.25, 0x56371a);
const shadow = material("Obsidian", 0x080817, 0.16, 0.48);
const ivory = material("Moonstone", 0x82afbe, 0.29, 0.34);
const enamel = material("Lapis", 0x112339, 0.55, 0.33);
const jade = material("Malachite", 0x146074, 0.45, 0.27, 0x021b1e);
const lip = material("Rose gold", 0xac513f, 0.36, 0.34, 0x210708);
const glow = material("Ember", 0xffecac, 0.15, 0.2, 0xffb536);
const white = material("Glint", 0xffffff, 0, 0.25, 0xffffff);
const aqua = material("Aurora", 0x93fff7, 0.06, 0.15, 0x4bf3e8);
const parts = new Map();
function solid(g, m) {
  if (!parts.has(m)) parts.set(m, []);
  if (g.index) g = g.toNonIndexed();
  g.deleteAttribute("uv");
  parts.get(m).push(g);
}
function mesh(name, geometry, mat, group = root) {
  const obj = new T.Mesh(geometry, mat);
  obj.name = name;
  group.add(obj);
  return obj;
}
function wire(points, r, m = bronze) {
  const c = new T.CatmullRomCurve3(points.map((p) => new V(...p)));
  solid(new T.TubeGeometry(c, Math.max(7, points.length * 2), r, 6), m);
}
function ball(x, y, z, r, m, sy = 1, sz = 1) {
  solid(new T.SphereGeometry(r, 12, 8).scale(1, sy, sz).translate(x, y, z), m);
}
function jewel(x, y, z, r, ry, m = jade, angle = 0) {
  solid(new T.OctahedronGeometry(r).scale(1, ry, 1).rotateZ(angle).translate(x, y, z), m);
}
function ring(x, y, z, r, thick, m = bronze) {
  solid(new T.TorusGeometry(r, thick, 6, 48).translate(x, y, z), m);
}
// A rectangular parametric patch with optional sculpted relative shape keys.
function patch(n, k, point, keys = []) {
  const g = new T.BufferGeometry(),
    idx = [];
  const coords = (key) => {
    const v = [];
    for (let j = 0; j <= k; j++) for (let i = 0; i <= n; i++) v.push(...point(i / n, j / k, key));
    return v;
  };
  const base = coords("");
  g.setAttribute("position", new T.Float32BufferAttribute(base, 3));
  for (let j = 0; j < k; j++)
    for (let i = 0; i < n; i++) {
      const a = j * (n + 1) + i,
        b = a + n + 1;
      idx.push(a, a + 1, b, a + 1, b + 1, b);
    }
  g.setIndex(idx);
  g.computeVertexNormals();
  // Patches converge at the poles and the corners of lips and lids.
  const normals = g.getAttribute("normal");
  for (let i = 0; i < normals.count; i++) {
    if (new V().fromBufferAttribute(normals, i).lengthSq() < 1e-8) normals.setXYZ(i, 0, 0, 1);
  }
  if (keys.length) {
    g.morphTargetsRelative = true;
    g.morphAttributes.position = keys.map((key) => {
      const attr = new T.Float32BufferAttribute(
        coords(key).map((v, i) => v - base[i]),
        3,
      );
      attr.name = key;
      return attr;
    });
  }
  return g;
}
const gaussian = (x, y, w, h) => exp(-((x * x) / (w * w) + (y * y) / (h * h)));
const radius = (y) => sqrt(max(0, 1 - ((y - 0.095) / 1.285) ** 2));
const width = (y) => 0.91 * radius(y) * (1 - 0.24 * max(0, -y - 0.12));
function relief(x, y) {
  const a = abs(x);
  return (
    0.14 * gaussian(x, y + 0.09, 0.12, 0.39) +
    0.18 * gaussian(x, y + 0.265, 0.122, 0.113) +
    0.082 * gaussian(a - 0.12, y + 0.29, 0.068, 0.059) -
    0.036 * gaussian(a - 0.077, y + 0.329, 0.043, 0.026) +
    0.074 * gaussian(a - 0.45, y + 0.13, 0.26, 0.21) -
    0.082 * gaussian(a - 0.37, y - 0.115, 0.27, 0.14) +
    0.055 * gaussian(a - 0.35, y - 0.34, 0.31, 0.09) +
    0.07 * gaussian(x, y + 0.54, 0.39, 0.2) +
    0.092 * gaussian(x, y + 0.91, 0.27, 0.17)
  );
}
function surface(x, y) {
  return 0.86 * radius(y) * sqrt(max(0, 1 - (x / width(y)) ** 2)) + relief(x, y);
}
mesh(
  "Porcelain",
  patch(
    160,
    104,
    (u, v, key) => {
      const angle = 2 * PI * (u - 0.5),
        y = -1.19 + 2.57 * v,
        x = width(y) * sin(angle),
        c = cos(angle);
      const jaw = key === "jawOpen" ? max(0, -y - 0.46) * 0.1 : 0;
      return [x, y - jaw, 0.86 * radius(y) * c + (c > 0 ? relief(x, y) : 0)];
    },
    ["jawOpen"],
  ),
  ivory,
);
const at = (x, y, h = 0.01) => [x, y, surface(x, y) + h];
function inlay(ps, r, m = bronze) {
  const c = new T.CatmullRomCurve3(ps.map(([x, y]) => new V(x, y, 0)));
  wire(
    c.getPoints(16).map((v) => at(v.x, v.y, 0.012)),
    r,
    m,
  );
}
// The mouth shapes meet at rest. The dark inner patch expands with the lips.
const mouthKeys = ["jawOpen", "smile", "frown"];
for (const section of ["Upper", "Cavity", "Lower"]) {
  const g = patch(
    48,
    7,
    (u, v, key) => {
      const t = u * 2 - 1,
        a = abs(t),
        w = 1 - t * t;
      const open = key === "jawOpen" ? 1 : 0,
        smile = key === "smile" ? 1 : key === "frown" ? -0.75 : 0;
      const x = t * (0.293 + 0.05 * smile - 0.036 * open);
      const mid = -0.55 - 0.012 * cos(PI * t * 2) * w + 0.014 * a + 0.064 * smile * a * a;
      const top = mid + w * (0.006 + 0.036 * open);
      const bottom = mid - w * (0.006 + 0.117 * open);
      let y = bottom + (top - bottom) * v,
        r = 0.023;
      if (section === "Upper") {
        y = top + v * w * (0.048 + 0.031 * sin(a * PI * 1.5));
        r = 0.046 + 0.035 * sin(v * PI);
      }
      if (section === "Lower") {
        y = bottom - (1 - v) * w * 0.078;
        r = 0.052 + 0.045 * sin(v * PI);
      }
      return [x, y, surface(x, y) + r * w + 0.007 + 0.065 * open * w];
    },
    mouthKeys,
  );
  mesh(section, g, section === "Cavity" ? shadow : lip);
}
for (const side of [-1, 1]) {
  const suffix = side === 1 ? "R" : "L";
  const sx = (x) => side * x;
  const line = (ps, r, m) =>
    inlay(
      ps.map(([x, y]) => [sx(x), y]),
      r,
      m,
    );
  line(
    [
      [0.038, -0.337],
      [0.089, -0.316],
      [0.129, -0.322],
      [0.144, -0.305],
    ],
    0.012,
    shadow,
  );
  line(
    [
      [0.022, 0.48],
      [0.047, 0.21],
      [0.066, 0.03],
      [0.092, -0.11],
    ],
    0.005,
    light,
  );
  // Eye rims, tapered brows and inset luminous sclera.
  for (const layer of ["Rim", "Kohl", "Eye"]) {
    const size = layer === "Rim" ? 1.14 : layer === "Kohl" ? 1.09 : 1;
    const g = patch(
      36,
      8,
      (u, v, key) => {
        const t = 2 * u - 1,
          arch = pow(max(0, 1 - t * t), 0.79);
        const x = sx(0.37 + size * t * 0.248);
        const height =
          (v - 0.48) *
          0.235 *
          size *
          (size + (key === "blink" ? -0.99 : key === "wide" ? 0.32 : 0));
        const y = 0.112 + 0.037 * t + height * arch;
        const z =
          surface(x, y) + 0.025 + (1.15 - size) * 0.17 + 0.045 * arch * (1 - (v * 2 - 1) ** 2);
        return [x, y, z];
      },
      ["blink", "wide"],
    );
    mesh(layer + suffix, g, layer === "Rim" ? bronze : layer === "Kohl" ? shadow : glow);
  }
  const iris = new G();
  iris.name = "Iris" + suffix;
  root.add(iris);
  iris.position.set(sx(0.366), 0.113, surface(0.366, 0.113) + 0.095);
  iris.rotation.y = side * 0.36;
  function disc(r, z, m, h = 1) {
    const g = new T.SphereGeometry(r, 24, 12).scale(1, h, 0.23).translate(0, 0, z);
    mesh("Lens", g, m, iris);
  }
  disc(0.108, 0, shadow);
  disc(0.094, 0.012, jade);
  disc(0.075, 0.023, aqua);
  disc(0.054, 0.034, shadow, 1.13);
  mesh(
    "Catchlight",
    new T.SphereGeometry(0.017, 12, 8).translate(-0.027, 0.039, 0.051),
    white,
    iris,
  );
  mesh(
    "Brow" + suffix,
    patch(
      28,
      3,
      (u, v, key) => {
        const x = sx(0.135 + u * 0.54);
        const y =
          0.302 +
          0.095 * sin(u * PI) +
          0.013 * u +
          0.06 * (v - 0.5) * (1 - u ** 2) +
          (key === "browUp" ? 0.11 * (1 - u * 0.54) : key === "grief" ? 0.101 * (1 - 2 * u) : 0);
        return at(x, y, 0.036 + 0.02 * sin(v * PI));
      },
      ["browUp", "grief"],
    ),
    enamel,
  );
  line(
    [
      [0.11, 0.13],
      [0.31, 0.253],
      [0.52, 0.256],
      [0.74, 0.314],
    ],
    0.012,
    bronze,
  );
  line(
    [
      [0.157, 0.021],
      [0.353, -0.06],
      [0.55, -0.013],
      [0.765, 0.175],
    ],
    0.012,
    bronze,
  );
  line(
    [
      [0.225, -0.047],
      [0.435, -0.13],
      [0.656, -0.043],
      [0.79, 0.088],
    ],
    0.006,
    light,
  );
  line(
    [
      [0.584, -0.025],
      [0.498, -0.227],
      [0.453, -0.459],
      [0.343, -0.726],
      [0.127, -1.04],
    ],
    0.008,
    bronze,
  );
  line(
    [
      [0.764, -0.091],
      [0.608, -0.31],
      [0.514, -0.391],
    ],
    0.007,
    light,
  );
  for (let i = 0; i < 5; i++) {
    const x = 0.279 + 0.054 * i,
      y = -0.131 - 0.03 * sin(i * 0.78);
    ball(...at(sx(x), y, 0.013), 0.013 - i * 0.001, light);
  }
  jewel(...at(sx(0.37), -0.236, 0.016), 0.024, 2.75, bronze);
  // A dark, fluted headpiece with concentric metal ribs.
  for (let i = 0; i < 6; i++) {
    const d = i * 0.072;
    const arc = [
      [0.02, 1.21 + d * 0.4, -0.07],
      [0.47 + d * 0.55, 1.14 + d * 0.34, 0.09],
      [0.78 + d, 0.74 + d * 0.35, 0.06],
      [0.91 + d, 0.16 + d * 0.16, 0.035],
      [0.88 + d, -0.4, 0.005],
      [0.69 + d * 1.45, -1.02, -0.19],
      [0.46 + d * 2.37, -1.56, -0.45],
    ].map(([x, y, z]) => [sx(x), y, z - d]);
    const [tx, ty, tz] = arc.at(-1);
    ball(tx, ty, tz, 0.105, bronze, 0.67);
    jewel(tx, ty - 0.04, tz + 0.078, 0.037, 2.8, i % 2 ? jade : light);
    wire(arc, 0.104, i % 2 ? enamel : jade);
    wire(
      arc.map(([x, y, z]) => [x, y, z + 0.099]),
      i % 2 ? 0.012 : 0.006,
      bronze,
    );
  }
  for (let i = 0; i < 4; i++) {
    line(
      [
        [0.015, 0.46 + i * 0.11],
        [0.25, 0.61 + i * 0.096],
        [0.58, 0.59 + i * 0.082],
        [0.801 - i * 0.058, 0.5 + i * 0.12],
      ],
      i === 0 ? 0.023 : 0.008,
      bronze,
    );
  }
  for (let i = 0; i < 5; i++) {
    const a = (0.18 + 0.079 * i) * PI,
      r = 1.36 + 0.105 * (i % 2);
    const x = sin(a) * r,
      y = cos(a) * r + 0.1;
    jewel(sx(x), y, -0.3, 0.079, 4.4, bronze, -side * a);
    jewel(sx(x), y, -0.218, 0.043, 4.05, enamel, -side * a);
    ball(sx(x), y, -0.18, 0.032, aqua);
  }
  for (let i = 0; i < 3; i++)
    ring(sx(0.928), 0.018, 0.225, 0.148 - i * 0.046, 0.016, i === 1 ? jade : bronze);
  ball(sx(0.928), 0.018, 0.24, 0.051, aqua);
  for (let i = -1; i <= 1; i++) {
    const x = sx(0.94 + i * 0.09),
      end = -0.79 - ((i + 1) % 3) * 0.133;
    wire(
      [
        [x, -0.085, 0.23],
        [x, end, 0.23],
      ],
      0.006,
      light,
    );
    for (let j = 0; j < 6; j++) ball(x, -0.16 + (j * (end + 0.16)) / 6, 0.234, 0.012, bronze);
    ball(x, end, 0.23, 0.026, light);
    jewel(x, end - 0.1, 0.23, 0.034, 3, jade);
  }
}
// Crown and the central cut stone.
for (let i = -2; i <= 2; i++) {
  const a = i * 0.146;
  jewel(1.56 * sin(a), 1.53 * cos(a), -0.13, 0.092, i === 0 ? 4.3 : 3.3, bronze, -a);
  jewel(1.56 * sin(a), 1.53 * cos(a), -0.048, 0.051, 3.4, enamel, -a);
}
for (const [x, y, r] of [
  [0, 0.698, 0.165],
  [0, 1.046, 0.064],
  [0, 0.391, 0.026],
  [0, -0.825, 0.039],
]) {
  const z = surface(x, y) + 0.034;
  jewel(x, y, z, r, 1.58, bronze);
  jewel(x, y, z + 0.035, r * 0.8, 1.58, jade);
  jewel(x, y, z + 0.085, r * 0.43, 1.6, aqua);
}

for (const [m, geometries] of parts) mesh(m.name, mergeGeometries(geometries), m);
const glb = await new GLTFExporter().parseAsync(root, { binary: true });
writeFileSync(new URL("../characters/oracle/assets/oracle.glb", import.meta.url), Buffer.from(glb));
