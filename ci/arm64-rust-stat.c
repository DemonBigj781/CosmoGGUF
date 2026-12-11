/* Rust's aarch64-unknown-linux-musl stat layout is not Cosmopolitan's.
 * Only the Rust archive's undefined fstat references are remapped here. */
#include <errno.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/stat.h>

struct arm_linux_stat {
    uint64_t dev, ino;
    uint32_t mode, nlink, uid, gid;
    uint64_t rdev, pad0;
    int64_t size;
    int32_t blksize, pad1;
    int64_t blocks;
    int64_t atime_sec, atime_nsec, mtime_sec, mtime_nsec, ctime_sec, ctime_nsec;
    uint32_t unused[2];
};
_Static_assert(sizeof(struct arm_linux_stat) == 128, "unexpected ARM64 Rust stat size");
_Static_assert(offsetof(struct arm_linux_stat, size) == 48, "unexpected ARM64 Rust size offset");
_Static_assert(offsetof(struct arm_linux_stat, blocks) == 64, "unexpected ARM64 Rust blocks offset");

static int seen;
int cosmo_gguf_rust_fstat_used(void) { return seen; }

int cosmo_gguf_rust_fstat(int fd, struct arm_linux_stat *out) {
    struct stat st;
    if (!out) {
        errno = EFAULT;
        return -1;
    }
    if (fstat(fd, &st) != 0) return -1;
    if ((uint64_t)st.st_nlink > UINT32_MAX ||
        st.st_blksize > INT32_MAX || st.st_blksize < INT32_MIN) {
        errno = EOVERFLOW;
        return -1;
    }
    *out = (struct arm_linux_stat){
        .dev = st.st_dev, .ino = st.st_ino, .mode = st.st_mode,
        .nlink = st.st_nlink, .uid = st.st_uid, .gid = st.st_gid,
        .rdev = st.st_rdev, .size = st.st_size, .blksize = st.st_blksize,
        .blocks = st.st_blocks,
        .atime_sec = st.st_atim.tv_sec, .atime_nsec = st.st_atim.tv_nsec,
        .mtime_sec = st.st_mtim.tv_sec, .mtime_nsec = st.st_mtim.tv_nsec,
        .ctime_sec = st.st_ctim.tv_sec, .ctime_nsec = st.st_ctim.tv_nsec,
    };
    seen = 1;
    return 0;
}
