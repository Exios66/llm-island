"""Constants shared by the viz tests that need no browser probe to import."""

# THREE.ACESFilmicToneMapping in the vendored three r170 (test_quality_logic checks it with the real three).
ACES_FILMIC = 4

# FNV-1a of the roof texture's 16x16 RGBA bytes (look.js). test_look_textures checks it in node and
# the page test in the browser, so the generator gives the same pixels in both.
ROOF_TEXTURE_HASH = "74b74f0f"

# FNV-1a of the grass_side texture's 16x16 RGBA bytes: the grass cells' sides; pinned like the roof.
GRASS_SIDE_TEXTURE_HASH = "f46cb98a"

# FNV-1a of the sun and moon sprites' 16x16 RGBA bytes (look.js spritePixels): pinned like the roof.
SUN_SPRITE_HASH = "4bb458c1"
MOON_SPRITE_HASH = "deb46153"
