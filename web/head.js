import * as T from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

import { lookingGlass, porcelain } from "./mirror.js";

const tau = Math.PI * 2;
function randomSource() {
  let seed = 519;
  return () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
}
// A stationary engraved brass astrolabe behind the mask, drawn once.
function halo() {
  const map = document.createElement("canvas");
  map.width = map.height = 1536;
  const c = map.getContext("2d"),
    rnd = randomSource();
  c.translate(768, 768);
  const gradient = c.createRadialGradient(0, 0, 245, 0, 0, 740);
  gradient.addColorStop(0, "#17434f");
  gradient.addColorStop(0.43, "#081e2a");
  gradient.addColorStop(1, "#000000");
  c.fillStyle = gradient;
  c.fillRect(-768, -768, 1536, 1536);
  function circle(x, y, r, alpha = 0.6, width = 1) {
    c.strokeStyle = "rgba(255,191,102," + alpha + ")";
    c.lineWidth = width;
    c.beginPath();
    c.arc(x, y, r, 0, tau);
    c.stroke();
  }
  for (const r of [395, 424, 434, 442, 504, 511, 558, 564, 617])
    circle(0, 0, r, r === 511 ? 0.86 : 0.44, r === 511 ? 3 : 1.4);
  for (let i = 0; i < 360; i++) {
    c.rotate(tau / 360);
    c.fillStyle = i % 5 ? "#997040" : "#e8bd74";
    c.fillRect(-0.8, 511, 1.6, i % 10 ? (i % 5 ? 6 : 13) : 28);
    if (i % 10 === 0) {
      circle(0, 480, 6, 0.79, 2);
      c.save();
      c.translate(0, 480);
      c.rotate(Math.PI / 4);
      c.strokeRect(-11, -11, 22, 22);
      c.restore();
    }
    if (i % 30 === 0) {
      circle(0, 564, 13, 0.8, 2);
      c.beginPath();
      c.moveTo(0, 588);
      c.lineTo(6, 612);
      c.lineTo(0, 667);
      c.lineTo(-6, 612);
      c.fill();
      circle(0, 290, 135, 0.28);
    }
  }
  for (let i = 0; i < 2000; i++) {
    const x = rnd() * 1500 - 750,
      y = rnd() * 1500 - 750;
    if (Math.hypot(x, y) > 710) continue;
    c.fillStyle = "rgba(255,219,152," + rnd() * 0.68 + ")";
    c.fillRect(x, y, 1.8, 1.8);
  }
  const texture = new T.CanvasTexture(map);
  texture.colorSpace = T.SRGBColorSpace;
  return new T.Mesh(
    new T.PlaneGeometry(5.86, 5.86),
    new T.MeshBasicMaterial({ map: texture, toneMapped: false }),
  );
}

export async function create(canvas, avatar) {
  const mirror = avatar === "mirror";
  const scene = new T.Scene();
  const camera = new T.PerspectiveCamera(29, 1, 0.1, 40);
  camera.position.set(0, 0, 8.98);
  const renderer = new T.WebGLRenderer({ canvas, antialias: true, powerPreference: "low-power" });
  renderer.toneMapping = T.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.12;
  const { scene: asset } = await new GLTFLoader().loadAsync("/oracle.glb");
  scene.add(asset);
  const mask = asset.getObjectByName("Oracle");
  const eyes = mirror ? [] : ["L", "R"].map((s) => asset.getObjectByName("Iris" + s));
  const keys = [];
  mask.traverse((mesh) => {
    if (mesh.morphTargetDictionary) keys.push(mesh);
  });
  const glow = mirror && porcelain(mask);
  if (mirror) mask.scale.set(1.025, 1.12, 1);
  const disc = mirror ? lookingGlass(randomSource()) : halo();
  disc.position.z = -1.1;
  scene.add(disc);
  const light = (color, power, x, y, z) => {
    const l = new T.DirectionalLight(color, power);
    l.position.set(x, y, z);
    scene.add(l);
    return l;
  };
  scene.add(new T.HemisphereLight(0xa2dbfe, 0x552546, mirror ? 0.62 : 1.02));
  light(mirror ? 0xfff1de : 0xffdeb1, 3.4, -4, 6, 5);
  light(mirror ? 0xa9c6ee : 0x36dfec, 2.3, 5, -1, 1.3);
  light(mirror ? 0xffe8c1 : 0xffc176, 5, 1, 5, -4);
  const fill = light(mirror ? 0x9cb7f0 : 0xfa9868, 0.65, -1, -4, 3);
  const dust = new T.BufferGeometry(),
    positions = [],
    random = randomSource();
  for (let i = 0; i < 500; i++) {
    positions.push((random() - 0.5) * 11, (random() - 0.5) * 6, -0.65 - random() * 0.4);
  }
  dust.setAttribute("position", new T.Float32BufferAttribute(positions, 3));
  const stars = new T.Points(
    dust,
    new T.PointsMaterial({ size: 0.027, color: 0xffda8b, transparent: true, opacity: 0.72 }),
  );
  scene.add(stars);
  return {
    resize(w, h) {
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      camera.zoom = Math.min(1, camera.aspect * 1.12);
      camera.updateProjectionMatrix();
    },
    draw(p, t) {
      mask.position.y = (mirror ? 0.025 : -0.055) + 0.035 * Math.sin(t * 1.49);
      mask.rotation.set(
        0.19 * p.y +
          0.026 * Math.sin(t * 0.97) +
          0.07 * p.sad +
          0.085 * p.think -
          0.06 * p.surprise - 0.14 * p.fear + 0.13 * p.anger,
        0.27 * p.x + 0.034 * Math.sin(t * 0.75),
        -0.094 * p.curious + 0.07 * p.listen + 0.018 * Math.sin(t * 1.9),
        "YXZ",
      );
      const blink = Math.max(p.blink, 0.23 * p.joy + 0.21 * p.sad + 0.16 * p.think + 0.32 * p.anger);
      if (mirror) {
        glow.color.setRGB(0.75 + p.fear * 0.25, 0.92 - p.fear * 0.25, 1 - p.fear * 0.6);
        mask.position.z = -0.48 * p.fear;
      }
      for (const [i, eye] of eyes.entries()) {
        const dx = p.x * 0.092 + 0.007 * Math.sin(t * 2);
        eye.position.x = (i ? 1 : -1) * 0.366 + dx;
        eye.position.y = 0.113 - 0.035 * p.y;
        eye.position.z = 0.834 - (i ? 1 : -1) * dx * 0.33;
        eye.scale.y = Math.max(0.005, 1 - blink);
        eye.visible = blink < 0.93;
      }
      const values = {
        jawOpen: p.mouth,
        smile: 0.78 * p.joy,
        frown: p.sad + p.anger + 0.6 * p.fear,
        blink,
        wide: (p.surprise + p.fear) * (1 - blink),
        grief: p.sad + 0.75 * p.fear - 0.85 * p.anger,
      };
      for (const obj of keys) {
        values.browUp =
          p.surprise + 0.7 * p.fear - 0.4 * p.anger + 0.44 * p.listen + (obj.name === "BrowL" ? 1 : 0.13) * p.curious;
        for (const [name, idx] of Object.entries(obj.morphTargetDictionary)) {
          obj.morphTargetInfluences[idx] = values[name] || 0;
        }
      }
      fill.intensity = 0.6 + 0.46 * p.joy + 0.09 * p.mouth;
      if (!mirror) disc.rotation.z = t * 0.012;
      stars.rotation.z = -t * 0.022;
      stars.material.opacity = 0.65 + 0.2 * Math.sin(t * 1.3);
      renderer.render(scene, camera);
    },
  };
}
