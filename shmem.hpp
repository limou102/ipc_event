#pragma once

#include <hip/hip_runtime.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <thread>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <cstring>
#include <cstdio>

using std::cout;
using std::endl;

#define CHECK(x, msg) \
    do { \
        if(!(x)) { \
            cout << "check failed at " << __LINE__ \
                << ", " << (msg) << endl; \
            std::terminate(); \
        } \
    } while(false)

constexpr size_t MAX_NUM_PROCESS = 8;

struct SharedMemoryInfo final {
    void  *addr  = nullptr;
    size_t size  = 0;
    int    shmFd = -1;

    SharedMemoryInfo() = default;

    SharedMemoryInfo(void *addr_, size_t size_, int shmFd_)
        : addr(addr_), size(size_), shmFd(shmFd_) {}
};

struct SharedStruct final {
    std::atomic<int> barrier, sense;
    hipIpcEventHandle_t sync_event_handles[MAX_NUM_PROCESS];
    hipIpcEventHandle_t exit_event_handles[MAX_NUM_PROCESS];
    hipIpcMemHandle_t buffer_mem_handles[MAX_NUM_PROCESS];
};

class FileGuard final {
public:
    static void wait_file(const std::string &path) {
        while (!std::filesystem::exists(path)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    static void create_file(const std::string &path) {
        std::ofstream file(path.c_str(), std::ios::app);
    }

public:
    explicit FileGuard(const std::string &path) : file_path_(path) {
        FileGuard::create_file(file_path_);
    }
    ~FileGuard() { std::filesystem::remove(file_path_); }

private:
    const std::string &file_path_;
};

inline int shared_memory_create(const char *name, size_t sz, SharedMemoryInfo *info) {
    info->size = sz;

    info->shmFd = shm_open(name, O_RDWR | O_CREAT, 0777);
    if (info->shmFd < 0) {
        return errno;
    }

    int status = ftruncate(info->shmFd, sz);
    if (status != 0) {
        return status;
    }

    info->addr = mmap(0, sz, PROT_READ | PROT_WRITE, MAP_SHARED, info->shmFd, 0);
    if (info->addr == nullptr) {
        return errno;
    }

    return 0;
}

inline int shared_memory_open(const char *name, size_t sz, SharedMemoryInfo *info) {
    info->size = sz;

    info->shmFd = shm_open(name, O_RDWR, 0777);
    if (info->shmFd < 0) {
        return errno;
    }

    info->addr = mmap(0, sz, PROT_READ | PROT_WRITE, MAP_SHARED, info->shmFd, 0);
    if (info->addr == nullptr) {
        return errno;
    }

    return 0;
}

inline void shared_memory_close(SharedMemoryInfo *info) {
    if (info->addr) {
        munmap(info->addr, info->size);
    }
    if (info->shmFd) {
        close(info->shmFd);
    }
}

inline void shared_memory_delete(const char *name) {
    shm_unlink(name);
}

inline void reusable_barrier(std::atomic<int> &barrier, std::atomic<int> &sense, size_t n) {

    static_assert(std::atomic<int>::is_always_lock_free);

    // Check-in
    int count = barrier.fetch_add(1, std::memory_order_acq_rel);
    if (count + 1 == static_cast<int>(n)) {
        sense.store(1, std::memory_order_release); // Last thread sets the sense
    } else {
        while (sense.load(std::memory_order_acquire) == 0) {
            std::this_thread::yield();
        }
    }

    // Check-out
    count = barrier.fetch_sub(1, std::memory_order_acq_rel);
    if (count - 1 == 0) {
        sense.store(0, std::memory_order_release); // Last thread resets the sense
    } else {
        while (sense.load(std::memory_order_acquire) == 1) {
            std::this_thread::yield();
        }
    }
}

inline SharedMemoryInfo* create_shared_memory_info(const char *shm_name, size_t rank, size_t num_process) {
    SharedMemoryInfo *info = new SharedMemoryInfo();

    const std::string barrier_path = "/tmp/barrier_" + std::string(shm_name);

    if (rank == 0) {
        CHECK(
            shared_memory_create(shm_name, sizeof(SharedStruct), info) == 0,
            "failed to create allgather handle");
        SharedStruct *shm = static_cast<SharedStruct *>(info->addr);

        // init shm
        memset(shm, 0, sizeof(*shm));
        new (const_cast<std::atomic<int> *>(&shm->barrier)) std::atomic<int>(0);
        new (const_cast<std::atomic<int> *>(&shm->sense)) std::atomic<int>(0);

        {
            const FileGuard file_guard(barrier_path);
            reusable_barrier(shm->barrier, shm->sense, num_process);
        }
    } else {
        int ret = 1;
        do {
            ret = shared_memory_open(shm_name, sizeof(SharedStruct), info);
        } while (ret != 0);

        SharedStruct *shm = static_cast<SharedStruct *>(info->addr);

        FileGuard::wait_file(barrier_path);
        reusable_barrier(shm->barrier, shm->sense, num_process);
    }
    return info;
}

inline void destroy_shared_memory_info(SharedMemoryInfo *info, const char *shm_name, size_t rank,
                                     size_t num_process) {
    if (rank == 0) {
        shared_memory_close(info);
        shared_memory_delete(shm_name);
    }
    delete info;
}
