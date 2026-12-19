import * as T from "three";

// Keep the rig's jaw and eyelid shapes. The mask has a single porcelain
// surface, a shallow, squared forehead and light behind the eye openings.
export function porcelain(mask) {
  const skin = new T.MeshStandardMaterial({
    color: 0xe5e3e1, roughness: 0.51, metalness: 0.13, side: T.DoubleSide,
  });
  const edge = skin.clone();
  edge.color.setHex(0xa3acba);
  const eyes = new T.MeshBasicMaterial({ color: 0xf2ffff, side: T.DoubleSide, toneMapped: false });
  for (const part of mask.children) {
    if (/^(Rim|Eye)[LR]$/.test(part.name)) {
      const pos = part.geometry.attributes.position;
      for (let i = 0; i < pos.count; i++) {
        pos.setY(i, pos.getY(i) - 0.12 * (Math.abs(pos.getX(i)) - 0.37));
      }
    }
    switch (part.name) {
      case "Porcelain": {
        part.material = skin;
        const g = part.geometry, pos = g.attributes.position;
        for (let i = 0; i < pos.count; i++) {
          const y = pos.getY(i);
          if (y > 0.5) {
            const u = Math.min(1, (y - 0.5) / 0.88);
            pos.setY(i, 0.5 + 0.61 * (1 - (1 - u) ** 2.2));
            pos.setX(i, pos.getX(i) * (1 + 0.23 * u * u));
          }
        }
        g.computeVertexNormals();
        break;
      }
      case "Upper":
      case "Lower":
        part.material = skin;
        // Let the contour blend into the face instead of a separate painted lip.
        part.geometry.translate(0, 0, -0.026);
        break;
      case "Cavity":
        break;
      case "EyeL":
      case "EyeR":
        part.material = eyes;
        break;
      case "RimL":
      case "RimR":
        part.material = edge;
        break;
      default:
        part.visible = false;
    }
  }
  return eyes;
}

// A gilt oval with interlaced stems, antique silver beads and four
// compass jewels. Draw the engraving only once, at texture resolution.
export function lookingGlass(random) {
  const map = document.createElement("canvas");
  map.width = map.height = 2048;
  const c = map.getContext("2d");
  c.translate(1024, 1024);
  const tau = 2 * Math.PI;
  const glass = c.createRadialGradient(-120, -40, 150, 0, 0, 955);
  for (const [r, color] of [[0,"#41647a"],[0.55,"#17364a"],[0.78,"#081729"],[0.87,"#07101a"],[1,"#000"]])
    glass.addColorStop(r, color);
  c.scale(0.775, 1);
  c.fillStyle = glass;
  c.fillRect(-1400, -1024, 2800, 2048);
  const gold = c.createLinearGradient(-450, -850, 480, 875);
  for (const [r, color] of [[0,"#a77642"],[0.12,"#ffecc0"],[0.33,"#ad7c44"],[0.51,"#62442b"],[0.72,"#e9c187"],[0.9,"#8f6139"],[1,"#f9dda8"]])
    gold.addColorStop(r, color);
  const circle = (x, y, r, color, weight) => {
    c.beginPath();
    c.arc(x, y, r, 0, tau);
    if (weight) {
      c.lineWidth = weight;
      c.strokeStyle = color;
      c.stroke();
    } else {
      c.fillStyle = color;
      c.fill();
    }
  };
  for (let i = 0; i < 2700; i++) {
    const x = random() * 1800 - 900, y = random() * 1800 - 900;
    if (Math.hypot(x, y) < 813)
      circle(x, y, random() * 1.8, "rgba(209,238,252," + random() * 0.6 + ")");
  }
  for (const [r, w] of [[785, 2], [805, 5], [818, 10], [829, 2], [872, 2], [884, 7], [898, 2]])
    circle(0, 0, r, gold, w);
  const stroke = (path, width, fill) => {
    const p = new Path2D(path);
    if (fill) {
      c.fillStyle = fill;
      c.fill(p);
    }
    c.strokeStyle = gold;
    c.lineWidth = width;
    c.stroke(p);
  };
  for (let i = 0; i < 96; i++) {
    c.save();
    c.rotate(i * tau / 96);
    stroke("M-56 -849 Q-28 -887 0 -851 Q28 -815 56 -849", 3);
    stroke("M-28 -850 L0 -870 L28 -850 L0 -830 Z", 1.6);
    circle(0, -850, 5, "#ffe9b4");
    for (const x of [-18, 0, 18]) circle(x, -891, 3, gold);
    if (i % 4 === 0) {
      stroke("M-22 -900 Q0 -915 0 -938 Q0 -915 22 -900 Q0 -887 -22 -900Z", 3, "#1b2d40");
      circle(0, -904, 4, "#f5d096");
    }
    if (i % 24 === 0) {
      for (const sign of [-1, 1]) {
        c.save();
        c.scale(sign, 1);
        stroke("M0 -788 C42 -831 156 -811 153 -874 C151 -939 64 -938 77 -887 C85 -858 126 -875 105 -895", 6);
        stroke("M12 -958 C64 -880 133 -987 237 -870 Q152 -932 53 -820Z", 4, "#10213a");
        stroke("M35 -930 Q85 -811 192 -821 Q90 -848 35 -930Z", 3, "#ab7743");
        c.restore();
      }
      stroke("M0 -1000 Q18 -901 90 -862 Q19 -838 0 -741 Q-19 -838 -90 -862 Q-18 -901 0 -1000Z", 5, "#142a40");
      stroke("M0 -946 L46 -862 L0 -795 L-46 -862Z", 5, "#2a7e83");
      stroke("M0 -940 L0 -800 L-32 -862Z", 1.5, "#92e6d7");
    }
    c.restore();
  }
  const texture = new T.CanvasTexture(map);
  texture.colorSpace = T.SRGBColorSpace;
  return new T.Mesh(new T.PlaneGeometry(5.03, 5.03),
    new T.MeshBasicMaterial({map: texture, toneMapped: false}));
}
