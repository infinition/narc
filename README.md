# NARC-RC (Neural Adaptive Rendering Cache with Radiance Cascades)

Moteur de rendu temps réel modulaire en Rust / `wgpu` / WGSL conçu pour Apple Silicon (Metal) et portable vers d'autres moteurs de jeu et le web (WebGPU). Il inclut un moteur de rendu externe complet pour Blender 5.2 LTS (`NARC-RC (Metal Radiance Cascades)`) et un compilateur de graphes de Shader Nodes vers WGSL.

Emplacement local : `/Users/infinition/Coding/NARC`
Lien add-on Blender 5.2 : `/Users/infinition/Library/Application Support/Blender/5.2/scripts/addons/narc_rc_engine` -> `/Users/infinition/Coding/NARC/blender_addon/narc_rc_engine`

## Architecture du projet

```text
/Users/infinition/Coding/NARC/
├── Cargo.toml
├── crates/
│   ├── narc-core/       # Mathématiques pures, FP16, encodage octaédrique, layout cache 5D, métriques PSNR
│   ├── narc-shader/     # Compilateur portable Shader Graph IR (JSON) -> WGSL (zéro dépendance Blender)
│   ├── narc-bake/       # Baker de référence CPU/analytique et sérialisation de cache
│   ├── narc-render/     # Moteur de rendu wgpu standalone (4 modes + split-screen)
│   ├── narc-app/        # Application interactive winit/egui + benchmark headless (--bench)
│   └── narc-blender/    # Bibliothèque native cdylib (libnarc_blender.dylib) C-ABI + Metal Radiance Cascades
├── shaders/             # Shaders WGSL (G-Buffer 6 MRT, Bake Cascades FP16, Ombres BVH + GTAO, Composite AgX + TAA)
├── blender_addon/
│   └── narc_rc_engine/  # Add-on Blender 5.2 (RenderEngine, sérialiseur de nœuds, bridge ctypes, locales)
├── locales/             # Fichiers de traduction i18n (fr / en) pour l'app standalone et l'add-on Blender
├── scripts/             # Scripts d'installation, lancement et vérification automatisée dans Blender
└── results/             # Sorties de benchmarks, rendus de vérification et bundles WGSL portables exportés
```

## État d'avancement (v7, commit `51a3237`)

### Implémenté et vérifié

- **Cache Radiance Cascades 3D FP16 résident GPU** : 3 cascades (`28x20x28x4x4`, `14x10x14x8x8`, `7x5x7x16x16`), empreinte totale **3.35 MiB VRAM**, zéro upload CPU->GPU par frame, lissage spatial 3D intra-tuile sur `C0`, démodulation stricte de l'albedo.
- **Compilateur portable Shader Nodes -> WGSL (`narc-shader`)** : aplatissement des `ShaderNodeGroup` imbriqués et `Reroute`, compilation dynamique sur Metal avec validation et repli PBR sécurisé. Supporte `Principled`, `Diffuse`, `Glossy`, `Toon`, `Emission`, `Mix Shader`, `Transparent`, `Shader to RGB` (alimenté par la vraie GI Radiance Cascades + ombres BVH + GTAO), `Noise`, `Wave`, `Voronoi`, `ColorRamp`, `Mix` (tous les modes dont `COLOR`/`SCREEN`/`MULTIPLY`/`ADD`), `Math`, `Vector Math`, `Vector Rotate`, `Map Range`, `Hue/Sat`, `Layer Weight`, `Fresnel`, `Ambient Occlusion`, `Mapping`, `Tex Sky`, `Tex Image`.
- **Bake GPU du ciel procédural** : les graphes `World` procéduraux (ex. `CYM_Sky_Group` avec soleil, lune, nuages, étoiles, brume) sont compilés en compute shader WGSL (`cs_bake_world`) et bakés en HDRI FP16 `2048x1024` sur Metal, utilisés à la fois en arrière-plan et en rebonds GI.
- **Pipeline géométrie et matériaux lourds** : maillages indexés, instancing GPU, frustum culling 6 plans sur AABB monde, textures arrays `1024x1024` (jusqu'à 256 couches, copie rapide sans rééchantillonnage sur 1024 px), `ShaderNodeMapping` UV, matériaux Geometry Nodes (`mesh.materials`), attributs UV/couleur (`POINT`, `CORNER`, `FACE`), BVH proxy stratifié (420k triangles).
- **Fluidité et qualité viewport / F12** :
  - Ombres douces BVH + GTAO demi-résolution avec upsample bilatéral joint 3x3.
  - Reprojection temporelle par vecteurs de mouvement (`prev_view_proj`) + résolution adaptative en mouvement + accumulation TAA progressive à l'arrêt.
  - Tonemapping AgX (Troy Sobotka) en viewport.
  - Sortie **HDR linéaire** + passes AOV **`Combined`, `Depth`, `Mist`, `Normal`** en F12 (compatibilité complète avec le Color Management et le Compositor Blender sans double tonemap).
  - Thread-safety complet (Mutex Rust + RLock Python avec verrou non bloquant en viewport).
- **Export portable Jeu / WebGPU** : opérateur `Exporter bundle portable WGSL (Jeu / WebGPU)` générant `manifest.json`, `compiled_materials.wgsl`, `compiled_world.wgsl` et les shaders cœur WGSL.
- **Internationalisation (i18n)** : interface FR / EN externalisée dans `locales/`.

### Benchmarks mesurés (Apple M5, Metal)

1. **Application standalone (1920x1080, 512 piliers, 200 frames)** :
   - Référence : `83.0 ms` (`12 FPS`)
   - NARC-RC : `3.69 ms` (`270.7 FPS`, `22.5x`, `4.79 MiB`, `55.96 dB` PSNR)
2. **Blender 5.2, scène PBR GI colonnade marbre (`scripts/verify_blender_addon.py`)** :
   - NARC-RC : `11.4 à 21.3 ms` GPU contre `1 498 à 1 689 ms` en référence (`70x à 148x`), bake `153 à 166 ms`, `3.35 MiB` FP16.
3. **Blender 5.2, scène de production `sylvanas2.blend` (17 898 726 triangles, `CYM_Surface` 90 nœuds + `CYM_Sky_Group` + Compositor)** :
   - Rendu F12 complet (960x540 + Compositor) : **NARC-RC `9.95 s`** contre **EEVEE `15.83 s`** (`1.59x` plus rapide qu'EEVEE).
   - Viewport GPU : **`13.74 ms` (`72.8 FPS`)**, bake GI **`168.1 ms`**, **`3.35 MiB`** VRAM FP16.

## Commandes pour reprendre le développement

### Compiler et lancer les tests unitaires

```bash
cd /Users/infinition/Coding/NARC
cargo build --release --workspace
cargo test --release --workspace
```

### Rebuilder et mettre à jour la bibliothèque native Blender

Important sur macOS (Apple Silicon / AMFI) : fermer Blender avant de remplacer la `.dylib` et toujours supprimer l'ancien fichier avant copie pour créer un nouvel inode signé proprement.

```bash
cd /Users/infinition/Coding/NARC
cargo build --release -p narc-blender
rm -f blender_addon/narc_rc_engine/libnarc_blender.dylib
cp target/release/libnarc_blender.dylib blender_addon/narc_rc_engine/libnarc_blender.dylib
```

Ou utiliser le script d'installation complet :

```bash
./scripts/install_blender_addon.sh
```

### Lancer les vérifications et démos

```bash
# Démo interactive standalone
cargo run --release -p narc-app

# Benchmark headless standalone (export JSON/CSV dans results/)
cargo run --release -p narc-app -- --bench

# Vérification automatisée dans Blender 5.2 LTS
/Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup --python /Users/infinition/Coding/NARC/scripts/verify_blender_addon.py

# Lancer Blender 5.2 sur la scène de test GI NARC-RC
/Applications/Blender.app/Contents/MacOS/Blender --python /Users/infinition/Coding/NARC/scripts/launch_blender_demo.py
```

## Prochaines étapes (Roadmap)

1. **Ray Tracing matériel Metal (`MTLAccelerationStructure`)** : remplacer le parcours BVH logiciel WGSL (actuellement plafonné à 420k triangles proxy) par le RT matériel Apple Silicon (gain attendu 10x à 30x sur les rayons, suppression du plafond proxy et rebake temps réel continu).
2. **Cascades GI en clipmaps centrées sur la caméra** : ancrer `C0` autour du sujet/caméra (ex. 4 m / 16 m / 64 m / 256 m) au lieu d'étirer une grille fixe sur toute la boîte englobante de la scène, plus boucle multi-rebonds GI.
3. **Débruiteur spatio-temporel (SVGF) et ReSTIR DI/GI** : support d'un nombre illimité de lumières projetant des ombres (actuellement 3 lumières shadow-casting) et convergence propre dès le mouvement.
4. **Transport matériel avancé** : transparence alpha-blend triée, verre/réfraction, volumétrie/brouillard 3D, synchronisation incrémentale des objets riggés/animés sans resynchronisation complète.
5. **Runtime WebGPU / WASM et intégration moteur de jeu** : lecteur autonome consommant directement les bundles exportés (`manifest.json` + `.wgsl` + géométrie/cache) dans le navigateur (WebGPU) ou embarqué via C-ABI / Rust dans Bevy, Godot ou Unity.
