# Credits and licensing

SamG-Coder publishes the original application, scene geometry, editable Blender files, textures, vegetation outputs and generated audio under the [MIT licence](LICENSE). The Rust port uses the Akari Vulkan renderer from CityDriveTest and rendering work from [SmartImposter](https://github.com/SamG-Coder/SmartImposter). The trees were generated using [TreeGen](https://github.com/SamG-Coder/ProcThreeTree). Its [copyright notice](licenses/TreeGen.txt) is included.

## Windows release

This software contains source code provided by NVIDIA Corporation. The Windows release uses NVIDIA® DLSS Ray Reconstruction and NGX. The NVIDIA code incorporated in the executable and the signed runtime in `assets/dlss` are proprietary. The MIT licence excludes NVIDIA components. They are provided solely for use as part of this application on supported NVIDIA hardware, subject to the NVIDIA RTX SDKs licence and supplement supplied in `licenses/NVIDIA-RTX-SDK.txt` with the Windows download. Those terms and restrictions apply to the NVIDIA portions. Keep their copyright notices intact. The SDK and runtime are excluded from the Git source tree. See [NVIDIA’s SDK repository and licence](https://github.com/NVIDIA/DLSS/blob/main/LICENSE.txt) before distributing builds with these components.

The Windows build includes open-source libraries. Their notices and terms are in [Cargo-Windows.txt](licenses/Cargo-Windows.txt). Third-party components and trademarks remain the property of their respective holders.
