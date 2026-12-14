"use strict";
// The viewer's pixel-art look: generated 16x16 block textures, a seeded colour jitter per block
// and a terrain atlas. Everything is computed from typed arrays at load time (no images, no
// canvas, no clock, no Math.random), so one HTML file always gives the same pixels.
//
// The textures are near white (every channel >= 120, mean luminance >= 190): they multiply the
// colours the scene already has. The outer texels of each face are darker than its centre, which
// bakes a soft shade into every block's edges and corners.
(function () {
  const SIZE = 16;
  const NAMES = Object.freeze([
    "grass", "grass_side", "sand", "path", "stone", "plank", "plaster", "brick", "roof", "leaves", "bark", "window", "door",
  ]);
  const JITTER = 0.06; // a block's lightness factor is 1 +- JITTER

  // A small integer hash of a cell, for deterministic colour variation.
  function cellHash(x, z) {
    let h = (Math.imul(x | 0, 374761393) + Math.imul(z | 0, 668265263)) | 0;
    h = Math.imul(h ^ (h >>> 13), 1274126177);
    return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
  }

  // sRGB hex mix of two 0xrrggbb colours (t in [0, 1]), channel by channel, rounded.
  function mixHex(a, b, t) {
    const ch = (shift) => Math.round(((a >> shift) & 255) * (1 - t) + ((b >> shift) & 255) * t);
    return (ch(16) << 16) | (ch(8) << 8) | ch(0);
  }

  // Seeded noise in [0, 1) for a texel of a named texture.
  function noise(seed, x, y, salt) {
    return cellHash(Math.imul(seed, 31) + x * 7 + (salt | 0) * 101, y * 13 + seed);
  }

  function seedOf(name) {
    let h = 17;
    for (let i = 0; i < name.length; i++) h = Math.imul(h ^ name.charCodeAt(i), 16777619);
    return h | 0;
  }

  // The base pattern of each texture: a function (x, y, n) -> [r, g, b] (0-255), where n(salt)
  // is the texel's noise. Kept light so that the colour a part has stays its colour. A fourth
  // element SOIL marks an earth texel (grass_side's lower rows): it does not change the pixels.
  const SOIL = "soil";
  const grey = (v) => [v, v, v];
  const PATTERNS = {
    grass(x, y, n) {
      const v = n(0);
      if (v < 0.18) return grey(206 + Math.floor(n(1) * 12));
      if (v > 0.9) return grey(252);
      return grey(232 + Math.floor(n(2) * 14));
    },
    grass_side(x, y, n) {
      // flipY is false: row 0 is the bottom of the face, so the grass band is in the last rows; the
      // rows under it are the earth (marked SOIL: a terrain atlas may give them a soil colour)
      if (y > 15 - (3 + (n(0) < 0.4 ? 1 : 0))) return grey(246 - Math.floor(n(1) * 10));
      return [214 + Math.floor(n(2) * 14), 206 + Math.floor(n(2) * 14), 196 + Math.floor(n(2) * 12), SOIL];
    },
    sand(x, y, n) {
      const v = n(0);
      if (v < 0.12) return grey(222 + Math.floor(n(1) * 8));
      if (v > 0.92) return grey(252);
      return grey(238 + Math.floor(n(2) * 10));
    },
    path(x, y, n) {
      const pebble = n(3) < 0.1;
      if (pebble) return grey(212 + Math.floor(n(1) * 10));
      return grey(234 + Math.floor(n(2) * 14) - (n(0) < 0.15 ? 12 : 0));
    },
    stone(x, y, n) {
      const row = y >> 3;
      const col = (x + (row ? 4 : 0)) & 7;
      if ((y & 7) === 7 || col === 0) return grey(204 + Math.floor(n(1) * 8));
      return grey(232 + Math.floor(n(2) * 18) - (n(0) < 0.1 ? 10 : 0));
    },
    plank(x, y, n) {
      if ((y & 3) === 3) return grey(204 + Math.floor(n(1) * 8));
      const end = (x + (y >> 2) * 5) % 16 === 0;
      if (end) return grey(208);
      const grain = (x + (y >> 2) * 3) % 5 === 0 ? 8 : 0;
      return grey(236 - grain + Math.floor(n(2) * 14) - (n(0) < 0.08 ? 14 : 0));
    },
    plaster(x, y, n) {
      const v = 240 + Math.floor(n(2) * 12);
      return grey(n(0) < 0.07 ? 222 : v);
    },
    brick(x, y, n) {
      const row = y >> 2;
      const col = (x + (row & 1 ? 4 : 0)) & 7;
      if ((y & 3) === 3 || col === 7) return grey(252); // mortar: pale, so the colour shows between the bricks
      const brickShade = 224 + (cellHash(row, (x + (row & 1 ? 4 : 0)) >> 3) < 0.5 ? 0 : 10);
      return grey(brickShade + Math.floor(n(2) * 10) - (n(0) < 0.08 ? 12 : 0));
    },
    roof(x, y, n) {
      const row = y >> 2;
      const edge = (y & 3) === 3;
      if (edge) return grey(200 + Math.floor(n(1) * 8));
      const seam = (x + (row & 1 ? 4 : 0)) % 8 === 0;
      if (seam) return grey(214);
      return grey(236 + Math.floor(n(2) * 14) - (row & 1 ? 8 : 0));
    },
    leaves(x, y, n) {
      const v = n(0);
      if (v < 0.2) return grey(190 + Math.floor(n(1) * 14));
      if (v > 0.78) return grey(252);
      return grey(226 + Math.floor(n(2) * 18));
    },
    bark(x, y, n) {
      const streak = cellHash(x, 7) < 0.35 ? 18 : 0;
      const knot = n(0) < 0.05 ? 20 : 0;
      return grey(238 - streak - knot + Math.floor(n(2) * 10) - (x % 4 === 0 ? 8 : 0));
    },
    window(x, y, n) {
      const frame = x < 2 || y < 2 || x > 13 || y > 13;
      if (frame) return grey(240);
      if (x === 7 || x === 8 || y === 7 || y === 8) return grey(236); // muntins
      return [206 + Math.floor(n(1) * 8), 224 + Math.floor(n(1) * 8), 248]; // pale glass
    },
    door(x, y, n) {
      if (x % 4 === 3) return grey(206); // plank seams
      if (x === 12 && y >= 7 && y <= 8) return grey(150); // handle
      const panel = x >= 3 && x <= 12 && y >= 3 && y <= 12;
      return grey((panel ? 222 : 236) + Math.floor(n(2) * 12));
    },
  };

  // The baked shade: the outer texel is darker, the next one a little, the corners a bit more.
  function edgeShade(x, y) {
    const d = Math.min(x, y, SIZE - 1 - x, SIZE - 1 - y);
    let f = d === 0 ? 0.78 : d === 1 ? 0.9 : 1;
    if (Math.min(x, SIZE - 1 - x) <= 1 && Math.min(y, SIZE - 1 - y) <= 1) f *= 0.93;
    return f;
  }

  function pixels(name) {
    if (!Object.hasOwn(PATTERNS, name)) throw new Error("VIZ.look: unknown texture " + name);
    const seed = seedOf(name);
    const pattern = PATTERNS[name];
    const data = new Uint8Array(SIZE * SIZE * 4);
    const soil = new Uint8Array(SIZE * SIZE); // 1 for an earth texel
    for (let y = 0; y < SIZE; y++) {
      for (let x = 0; x < SIZE; x++) {
        const rgb = pattern(x, y, (salt) => noise(seed, x, y, salt));
        const f = edgeShade(x, y);
        const i = (y * SIZE + x) * 4;
        for (let c = 0; c < 3; c++) data[i + c] = Math.min(255, Math.max(0, Math.round(rgb[c] * f)));
        data[i + 3] = 255;
        soil[y * SIZE + x] = rgb[3] === SOIL ? 1 : 0;
      }
    }
    return { size: SIZE, data, soil };
  }

  // FNV-1a of the pixel bytes: a compact way for tests to pin what the generator draws.
  function fnv(bytes) {
    let h = 0x811c9dc5;
    for (const b of bytes) h = Math.imul(h ^ b, 16777619) >>> 0;
    return h.toString(16).padStart(8, "0");
  }
  const hash = (name) => fnv(pixels(name).data);
  const spriteHash = (name) => fnv(spritePixels(name).data);

  // A seeded lightness factor in [1 - JITTER, 1 + JITTER] for the block at (x, y, z).
  function jitter(x, y, z) {
    const q = (v) => (Number.isFinite(v) ? Math.round(v * 8) | 0 : 0);
    let h = (Math.imul(q(x), 374761393) + Math.imul(q(y), 668265263) + Math.imul(q(z), 1274126177)) | 0;
    h = Math.imul(h ^ (h >>> 15), 2246822519);
    h = Math.imul(h ^ (h >>> 13), 3266489917);
    const u = ((h ^ (h >>> 16)) >>> 0) / 4294967296;
    return 1 - JITTER + 2 * JITTER * u;
  }

  // A texture of tile x tile cells: each cell one of `shades` (chosen by cellHash, as the flat
  // shade texture did) times the 16x16 pattern `name`. One cell is one 16x16 block. With `soil` (a
  // hex), the pattern's earth texels (SOIL) take that colour instead of the cell's shade: grass_side
  // then has a band of grass over brown earth.
  function terrainPixels(shades, tile, name, soil) {
    if (!Array.isArray(shades) || shades.length === 0) throw new Error("VIZ.look.terrainPixels: shades must be a non-empty array");
    const pattern = pixels(name || "grass");
    const pat = pattern.data;
    const earth = Number.isInteger(soil) ? [(soil >> 16) & 255, (soil >> 8) & 255, soil & 255] : null;
    const n = tile * SIZE;
    const data = new Uint8Array(n * n * 4);
    // one 16 x 16 block per shade (the pattern times the shade), copied into every cell of that shade
    const blocks = shades.map((c) => {
      const rgb = [(c >> 16) & 255, (c >> 8) & 255, c & 255];
      const block = new Uint8Array(SIZE * SIZE * 4);
      for (let p = 0; p < block.length; p += 4) {
        const colour = earth && pattern.soil[p >> 2] ? earth : rgb;
        for (let k = 0; k < 3; k++) block[p + k] = Math.round((colour[k] * pat[p + k]) / 255);
        block[p + 3] = 255;
      }
      return block;
    });
    for (let j = 0; j < tile; j++) {
      for (let i = 0; i < tile; i++) {
        const block = blocks[Math.min(Math.floor(cellHash(i, j) * shades.length), shades.length - 1)];
        for (let y = 0; y < SIZE; y++) data.set(block.subarray(y * SIZE * 4, (y + 1) * SIZE * 4), ((j * SIZE + y) * n + i * SIZE) * 4);
      }
    }
    return { size: n, data };
  }

  // --- sprites: coloured discs with an alpha edge (the sun and the moon) ----------------------
  // Not multiplied by a colour like the block textures: they carry their own colours.
  const SPRITES = Object.freeze(["sun", "moon"]);
  const SPRITE_PATTERNS = {
    // a round warm disc, a lighter rim and a faint glow ring
    sun(x, y, d, n) {
      if (d <= 5.2) return [255, 196 + Math.floor(n(1) * 24), 64 + Math.floor(n(2) * 24), 255];
      if (d <= 6.6) return [255, 238 - Math.floor(n(1) * 8), 160 + Math.floor(n(2) * 12), 255];
      if (d <= 7.7) return [255, 232, 150, 90];
      return [0, 0, 0, 0];
    },
    // a pale round disc with a few darker crater texels
    moon(x, y, d, n, craters) {
      if (d > 6.6) return [0, 0, 0, 0];
      const shade = Math.floor(n(1) * 8);
      if (craters.has(y * SIZE + x)) return [176, 186, 206, 255];
      return d > 5.6 ? [228 - shade, 234 - shade, 248, 255] : [236 - shade, 240 - shade, 252, 255];
    },
  };

  // Three seeded crater texels well inside the moon, no two touching.
  function craterTexels(seed) {
    const found = [];
    for (let k = 0; found.length < 3 && k < 200; k++) {
      const x = 3 + Math.floor(noise(seed, k, 1, 5) * 10);
      const y = 3 + Math.floor(noise(seed, k, 2, 5) * 10);
      const r = Math.hypot(x - 7.5, y - 7.5);
      if (r > 4.2 || r < 2.2) continue; // not at the centre
      if (found.some(([a, b]) => Math.abs(a - x) <= 1 && Math.abs(b - y) <= 1)) continue;
      found.push([x, y]);
    }
    return new Set(found.map(([x, y]) => y * SIZE + x));
  }

  function spritePixels(name) {
    if (!Object.hasOwn(SPRITE_PATTERNS, name)) throw new Error("VIZ.look: unknown sprite " + name);
    const seed = seedOf(name);
    const craters = craterTexels(seed);
    const data = new Uint8Array(SIZE * SIZE * 4);
    for (let y = 0; y < SIZE; y++) {
      for (let x = 0; x < SIZE; x++) {
        const d = Math.hypot(x - 7.5, y - 7.5);
        data.set(SPRITE_PATTERNS[name](x, y, d, (salt) => noise(seed, x, y, salt), craters), (y * SIZE + x) * 4);
      }
    }
    return { size: SIZE, data };
  }

  // --- textures (need three) -----------------------------------------------------------------

  let THREE = null;
  const textures = new Map();

  function dataTexture(data, size) {
    const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
    tex.magFilter = THREE.NearestFilter;
    tex.minFilter = THREE.NearestMipmapLinearFilter;
    tex.generateMipmaps = true;
    tex.needsUpdate = true;
    return tex;
  }

  VIZ.look = {
    NAMES,
    SPRITES,
    JITTER,
    mixHex,
    spritePixels,
    spriteHash,
    // A sun or moon sprite as a texture: nearest-filtered, no mipmaps, clamped at the edge.
    spriteTexture(name) {
      if (!THREE) throw new Error("VIZ.look.spriteTexture: call VIZ.look.use(THREE) first");
      const key = "sprite|" + name;
      if (!textures.has(key)) {
        const p = spritePixels(name);
        const tex = new THREE.DataTexture(p.data, p.size, p.size, THREE.RGBAFormat);
        tex.colorSpace = THREE.SRGBColorSpace;
        tex.magFilter = tex.minFilter = THREE.NearestFilter;
        tex.generateMipmaps = false;
        tex.needsUpdate = true;
        textures.set(key, tex);
      }
      return textures.get(key);
    },
    SIZE,
    cellHash,
    pixels,
    hash,
    fnv,
    jitter,
    terrainPixels,
    // Bind the three.js module the textures are made with (scene.js does it once it has it).
    use(three) {
      if (THREE !== three) textures.clear();
      THREE = three;
    },
    texture(name) {
      if (!THREE) throw new Error("VIZ.look.texture: call VIZ.look.use(THREE) first");
      if (!textures.has(name)) {
        const p = pixels(name);
        textures.set(name, dataTexture(p.data, p.size));
      }
      return textures.get(name);
    },
    // The terrain atlas as a texture, cached by its shades, tile, pattern and soil like the others.
    terrainTexture(shades, tile, name, soil) {
      const key = ["terrain", name || "grass", tile, shades.join(","), Number.isInteger(soil) ? soil : ""].join("|");
      if (!textures.has(key)) {
        const p = terrainPixels(shades, tile, name, soil);
        textures.set(key, dataTexture(p.data, p.size));
      }
      return textures.get(key);
    },
  };
})();
