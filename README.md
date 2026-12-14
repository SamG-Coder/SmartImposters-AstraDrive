# SmartImposters-AstraDrive

Drive a sports coupe from a palm-lined boulevard, across a high bridge and into the city at night. Astra Drive runs in the Akari Vulkan renderer from CityDriveTest. The Windows build uses NVIDIA® DLSS Ray Reconstruction in Quality mode.

**[Download for Windows x64](https://github.com/SamG-Coder/SmartImposters-AstraDrive/releases/latest/download/AstraDrive-Windows-x64-v1.0.1.zip)** · [Release notes and checksum](https://github.com/SamG-Coder/SmartImposters-AstraDrive/releases/latest) · [Editable scene](scene/Art)

![Astra Drive approaching the bridge, rendered in the Windows build](gallery/boulevard.png)

## Play

1. Use a Windows x64 PC with a GeForce RTX GPU, a current NVIDIA driver and Vulkan ray tracing support. The test system used an RTX 5080.
2. Extract the whole ZIP. Keep `scene`, `assets` and `licenses` beside `AstraDrive.exe`. The first run builds a texture cache.
3. Launch **AstraDrive.exe**. The car follows the route automatically. Steer or accelerate to take control. Press **F1** to check the active renderer and controls.

The drive follows one 1.83 km route and loops at the end. Oncoming lanes, exits and side streets are scenery and traffic routes. The steering and following models are designed for the main carriageway. The drive does not simulate crash damage or an open-world street network.

| Key | Action |
| --- | --- |
| W / ↑ | Take control and accelerate |
| A, D / ←, → | Steer |
| S / ↓ / Space | Brake |
| Tab | Toggle guided driving from the current position |
| C | Cycle chase, bonnet, front, elevated and side cameras |
| 1–6 | Jump to six points on the route |
| R | Restart the guided drive |
| P / Esc | Pause or resume |
| F1 | Show controls and rendering status |
| F11 / Alt + Enter | Toggle fullscreen |
| Alt + F4 | Close |

The PlayStation HID input reader also maps left stick, R2 and L2 to steering, throttle and brake.

![Elevated route at the fork](gallery/fork.png)

## Explore the models

Open [Causeway.blend](scene/Art/Causeway.blend) in Blender with the rest of the folder in place. It links [Buildings.blend](scene/Art/Buildings.blend) and the [nine traffic models](scene/Art/Vehicles). [Fastback.blend](scene/Art/Fastback.blend) contains the player car, its cabin, glass and wheels. [Trees](scene/Art/Trees) contains the five original TreeGen recipes and PTT exports.

The game reads the [runtime meshes and placement tables](scene/Content/Data) and [texture maps](scene/Art/Maps). These are parallel exports of the Blender assets. Saving a change in a Blender document does not automatically regenerate a runtime file. See the [original project’s authoring tools](https://github.com/SamG-Coder/UnrealAstraTest/tree/main/UnrealAstraTest/Tools) and the [Vulkan importer](src/assets.rs).

The [scene manifest](scene.json) lists 156 mesh files containing 13,268,252 triangles before instancing, 1,386 placements (including 78 parked-car window layers), 51 texture maps and 12 Blender documents. All of them are included in the download. The application uses the same route, 364 light positions, vehicle models and audio sources as the [Unreal Astra Test](https://github.com/SamG-Coder/UnrealAstraTest) scene. The renderer, camera exposure and vehicle simulation differ.

![Side view through the cabin](gallery/cabin.png)

## Build on Windows

Install stable Rust with the MSVC toolchain, Visual Studio C++ Build Tools, and the Vulkan SDK with `glslangValidator` on PATH. For DLSS, get the [NVIDIA DLSS SDK](https://github.com/NVIDIA/DLSS) and a matching production Ray Reconstruction runtime under NVIDIA's terms. The signed runtime is included with the Windows application. The source checkout excludes the SDK and DLLs.

```powershell
$env:DLSS_SDK = 'C:\SDKs\DLSS'
New-Item -ItemType Directory -Force assets\dlss
Copy-Item "$env:DLSS_SDK\lib\Windows_x86_64\rel\nvngx_dlssd.dll" assets\dlss
cargo build --release --locked
.\target\release\AstraDrive.exe
```

The engine loads the scene relative to the executable or from `--project PATH`. On Windows it stores cache data under `%LOCALAPPDATA%\SmartImposters-AstraDrive`. If the SDK is absent, Cargo builds without DLSS. Use `--taa` explicitly for a development run with the temporal AA path. Both paths require hardware ray tracing.

## Verify

```powershell
python tools\verify_scene.py
cargo test --release --locked --workspace
$check = Start-Process .\target\release\AstraDrive.exe -ArgumentList '--check-drive' -Wait -PassThru
if ($check.ExitCode) { throw 'Drive verification failed' }
```

Use Python 3.11 or newer for the file checks. The driving test loads the complete scene, requires DLSS Quality, then runs the guided route and three manual handoffs at 60 simulation steps per second. It checks lane bounds, forward jumps and approximate vehicle envelopes. For a still image use `--shot boulevard.png --time 2.38`. Use `--gallery views` for six road views and two car views.

## Licence

The original code and models use the [MIT licence](LICENSE). NVIDIA components in the Windows release have separate terms. See [credits and third-party notices](NOTICE.md).
