set -ex

/opt/rocm/llvm/bin/clang++ -xhip ipc_event.cpp -o ipc_event \
    --offload-arch=native \
    -DNDEBUG \
    -O2 \
    -std=c++17 \
    -I/opt/rocm/include/
