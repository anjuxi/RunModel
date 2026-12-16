# Third party notices

This folder redistributes prebuilt binaries. The licenses below apply to them. All license texts are in `LICENSES/`.

## llama.cpp and ggml

`llama-cli.exe` and `llama-server.exe` are unmodified builds of [llama.cpp](https://github.com/ggml-org/llama.cpp) version `1.1.1-dev`. llama.cpp and ggml are released under the MIT license, copyright (c) 2023-2026 The ggml authors.

- License text: `LICENSES/llama.cpp-LICENSE.txt`
- Source code: https://github.com/ggml-org/llama.cpp

Because MIT only requires keeping the copyright notice, redistributing the binaries is allowed without publishing build changes. This build used `GGML_NATIVE=ON` and CPU backend only; no source was modified.

## Libraries linked into the binaries

Both executables statically link a number of MIT licensed libraries from the llama.cpp source tree, including cpp-httplib, nlohmann/json and the bundled UI assets. Their notices are shipped with the llama.cpp source; see the `vendor/` directory of the upstream repository.

## MinGW-w64 runtime DLLs

`libgcc_s_seh-1.dll`, `libstdc++-6.dll`, `libgomp-1.dll` and `libwinpthread-1.dll` are runtime components of the GCC / MinGW-w64 toolchain and are redistributed here unchanged, byte for byte as installed by MinGW-w64 gcc 15.2.0.

They are distributed under the GNU General Public License version 3, with the GCC Runtime Library Exception. The exception is what allows shipping programs built with GCC without making the program itself GPL. The DLLs themselves remain GPLv3.

- `LICENSES/gcc-COPYING3.txt`: GPLv3 full text
- `LICENSES/gcc-COPYING3.LIB.txt`: GPLv3 with GCC Runtime Library Exception
- `LICENSES/gcc-COPYING.RUNTIME.txt`: the runtime exception text
- MinGW-w64 source: https://github.com/mingw-w64/mingw-w64
- GCC source: https://gcc.gnu.org/git/gcc.git

The exact sources for gcc 15.2.0 are also available from https://winlibs.com/ (MinGW-w64 builds) and from the GCC release archives. If you redistribute this folder, keep these license files next to the DLLs.

A practical compliance note: GPLv3 section 6 expects the source or a written offer to travel with the object code. Distributing the DLLs verbatim while linking to the upstream GCC and mingw-w64 repositories is the common practice for toolchain runtimes, but if you want to be strict, also ship the matching GCC source tarball, or add a written offer in your release notes pointing at the exact gcc 15.2.0 source archive.

## Models

No model weights are included. GGUF files are downloaded by the user, and each model carries its own license, for example Apache-2.0 for Qwen3. Check the model card before any redistribution or commercial use.

## Documentation and scripts

The three `.bat` files and the Markdown files are released under the MIT license, see `LICENSE`.
